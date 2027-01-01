#include "../include/garment_pod.cuh"
#include <math.h>
#include <stdint.h>

// 2026-2027 AvbdSchurPaa GPU Kernels for MRelay Garment Core v0.3.0:
// - Colored Augmented Vertex Block Descent (AVBD) 3x3 vertex block Newton
// - Local Schur Relaxation (SchurVBD) with symmetric 3x3 Jacobi SPD clamping
// - StiffGIPC C^2-continuous clamped cubic inexact I_5 strain limiting
// - Orthotropic StVK membrane + discrete dihedral bending + local Rayleigh damping
// - Per-constraint AVBD dual multiplier & adaptive penalty updates

struct D3 {
    double x, y, z;
};

struct M3 {
    double m[3][3];
};

__device__ __forceinline__ D3 d3_make(double x, double y, double z) {
    D3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

__device__ __forceinline__ D3 d3_load(const float* ptr, uint32_t idx) {
    return d3_make(
        (double)ptr[3u * idx + 0u],
        (double)ptr[3u * idx + 1u],
        (double)ptr[3u * idx + 2u]
    );
}

__device__ __forceinline__ void d3_store(float* ptr, uint32_t idx, D3 v) {
    ptr[3u * idx + 0u] = (float)v.x;
    ptr[3u * idx + 1u] = (float)v.y;
    ptr[3u * idx + 2u] = (float)v.z;
}

__device__ __forceinline__ D3 d3_add(D3 a, D3 b) { return d3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ D3 d3_sub(D3 a, D3 b) { return d3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ D3 d3_scale(D3 a, double s) { return d3_make(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ double d3_dot(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double d3_norm2(D3 a) { return d3_dot(a, a); }
__device__ __forceinline__ double d3_norm(D3 a) { return sqrt(d3_norm2(a)); }
__device__ __forceinline__ D3 d3_cross(D3 a, D3 b) {
    return d3_make(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ __forceinline__ M3 m3_zero() {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = 0.0;
    return r;
}

__device__ __forceinline__ M3 m3_diag(double s) {
    M3 r = m3_zero();
    r.m[0][0] = s;
    r.m[1][1] = s;
    r.m[2][2] = s;
    return r;
}

__device__ __forceinline__ M3 m3_add(M3 a, M3 b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][j] + b.m[i][j];
    return r;
}

__device__ __forceinline__ M3 m3_sub(M3 a, M3 b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][j] - b.m[i][j];
    return r;
}

__device__ __forceinline__ M3 m3_scale(M3 a, double s) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[i][j] * s;
    return r;
}

__device__ __forceinline__ M3 m3_outer(D3 a, D3 b) {
    M3 r;
    double av[3] = {a.x, a.y, a.z};
    double bv[3] = {b.x, b.y, b.z};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = av[i] * bv[j];
    return r;
}

__device__ __forceinline__ M3 m3_mul(M3 a, M3 b) {
    M3 r = m3_zero();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

__device__ __forceinline__ M3 m3_transpose(M3 a) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[j][i];
    return r;
}

__device__ __forceinline__ D3 m3_mul_vec(M3 a, D3 v) {
    return d3_make(
        a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
        a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
        a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z
    );
}

__device__ __forceinline__ M3 m3_sym(M3 a) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = 0.5 * (a.m[i][j] + a.m[j][i]);
    return r;
}

// Cyclic Jacobi 3x3 symmetric eigendecomposition: outputs eigenvalues and orthogonal eigenvectors V.
__device__ __forceinline__ void sym_3x3_eigen_dev(M3 h_in, double out_evals[3], M3* out_v) {
    M3 a = m3_sym(h_in);
    M3 v = m3_diag(1.0);
    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int p_idx = 0; p_idx < 3; ++p_idx) {
            int p = pairs[p_idx][0];
            int q = pairs[p_idx][1];
            double apq = a.m[p][q];
            if (fabs(apq) <= 1e-18) continue;
            double tau = (a.m[q][q] - a.m[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0)
                ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double app = a.m[p][p];
            double aqq = a.m[q][q];
            a.m[p][p] = app - t * apq;
            a.m[q][q] = aqq + t * apq;
            a.m[p][q] = 0.0;
            a.m[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = a.m[r][p];
            double arq = a.m[r][q];
            a.m[r][p] = c * arp - s * arq;
            a.m[p][r] = a.m[r][p];
            a.m[r][q] = s * arp + c * arq;
            a.m[q][r] = a.m[r][q];
            for (int row = 0; row < 3; ++row) {
                double vrp = v.m[row][p];
                double vrq = v.m[row][q];
                v.m[row][p] = c * vrp - s * vrq;
                v.m[row][q] = s * vrp + c * vrq;
            }
        }
    }
    out_evals[0] = a.m[0][0];
    out_evals[1] = a.m[1][1];
    out_evals[2] = a.m[2][2];
    *out_v = v;
}

// Cyclic Jacobi 3x3 symmetric SPD projection: clamps all eigenvalues to >= min_eig.
__device__ __forceinline__ M3 project_sym_3x3_spd_dev(M3 h_in, double min_eig) {
    double evals[3];
    M3 v;
    sym_3x3_eigen_dev(h_in, evals, &v);
    M3 out = m3_zero();
    for (int k = 0; k < 3; ++k) {
        double lam = fmax(evals[k], min_eig);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out.m[i][j] += lam * v.m[i][k] * v.m[j][k];
    }
    return m3_sym(out);
}

__device__ __forceinline__ bool inv_sym_3x3_dev(M3 a, M3* out_inv) {
    double a00 = a.m[0][0], a01 = a.m[0][1], a02 = a.m[0][2];
    double a11 = a.m[1][1], a12 = a.m[1][2], a22 = a.m[2][2];
    double c00 = a11 * a22 - a12 * a12;
    double c01 = -(a01 * a22 - a12 * a02);
    double c02 = a01 * a12 - a11 * a02;
    double c11 = a00 * a22 - a02 * a02;
    double c12 = -(a00 * a12 - a01 * a02);
    double c22 = a00 * a11 - a01 * a01;
    double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!isfinite(det) || fabs(det) < 1e-24) return false;
    double inv_det = 1.0 / det;
    out_inv->m[0][0] = c00 * inv_det;
    out_inv->m[0][1] = c01 * inv_det;
    out_inv->m[0][2] = c02 * inv_det;
    out_inv->m[1][0] = c01 * inv_det;
    out_inv->m[1][1] = c11 * inv_det;
    out_inv->m[1][2] = c12 * inv_det;
    out_inv->m[2][0] = c02 * inv_det;
    out_inv->m[2][1] = c12 * inv_det;
    out_inv->m[2][2] = c22 * inv_det;
    return true;
}

// Compute orthotropic StVK + StiffGIPC C^2 clamped cubic inexact I_5 contribution
// for local vertex `slot` in triangle `c`.
__device__ __forceinline__ void eval_tri_stvk_and_i5_slot(
    const TriStvkConstraintPod& c,
    const float* pos_xyz,
    int slot,
    bool use_i5,
    double i5_weight,
    D3* out_g,
    M3* out_h_diag,
    M3 out_h_off[3]
) {
    D3 x0 = d3_load(pos_xyz, c.v[0]);
    D3 x1 = d3_load(pos_xyz, c.v[1]);
    D3 x2 = d3_load(pos_xyz, c.v[2]);
    D3 e1 = d3_sub(x1, x0);
    D3 e2 = d3_sub(x2, x0);

    double d00 = (double)c.dm_inv[0], d10 = (double)c.dm_inv[1];
    double d01 = (double)c.dm_inv[2], d11 = (double)c.dm_inv[3];
    double bu[3] = {-(d00 + d10), d00, d10};
    double bv[3] = {-(d01 + d11), d01, d11};

    D3 fu = d3_add(d3_scale(e1, d00), d3_scale(e2, d10));
    D3 fv = d3_add(d3_scale(e1, d01), d3_scale(e2, d11));

    double euu = 0.5 * (d3_dot(fu, fu) - 1.0);
    double evv = 0.5 * (d3_dot(fv, fv) - 1.0);
    double guv = d3_dot(fu, fv);

    double comp = fmax((double)c.comp_ratio, 1e-4);
    double ku = (euu < 0.0) ? fmax((double)c.stretch_warp * comp, 1e-3) : fmax((double)c.stretch_warp, 1e-3);
    double kv = (evv < 0.0) ? fmax((double)c.stretch_weft * comp, 1e-3) : fmax((double)c.stretch_weft, 1e-3);
    double ks = fmax((double)c.shear, 1e-3);
    double nu = fmin(fmax((double)c.poisson, 0.0), 0.48);
    double c_nu = 1.0 / (1.0 - nu * nu);
    double k_uv = nu * sqrt(ku * kv);

    double suu = c_nu * (ku * euu + k_uv * evv);
    double svv = c_nu * (k_uv * euu + kv * evv);
    double suv = ks * guv;
    double area = (double)c.rest_area;

    D3 p_u = d3_add(d3_scale(fu, suu), d3_scale(fv, suv));
    D3 p_v = d3_add(d3_scale(fu, suv), d3_scale(fv, svv));

    *out_g = d3_scale(d3_add(d3_scale(p_u, bu[slot]), d3_scale(p_v, bv[slot])), area);

    double suu_psd = fmax(suu, 0.0);
    double svv_psd = fmax(svv, 0.0);
    double c_uu = c_nu * ku;
    double c_vv = c_nu * kv;
    double c_uv = c_nu * k_uv;

    D3 g_u_a = d3_scale(fu, bu[slot]);
    D3 g_v_a = d3_scale(fv, bv[slot]);
    D3 g_s_a = d3_add(d3_scale(fu, bv[slot]), d3_scale(fv, bu[slot]));

    for (int b = 0; b < 3; ++b) {
        D3 g_u_b = d3_scale(fu, bu[b]);
        D3 g_v_b = d3_scale(fv, bv[b]);
        D3 g_s_b = d3_add(d3_scale(fu, bv[b]), d3_scale(fv, bu[b]));

        M3 h = m3_scale(m3_outer(g_u_a, g_u_b), c_uu);
        h = m3_add(h, m3_scale(m3_outer(g_v_a, g_v_b), c_vv));
        h = m3_add(h, m3_scale(m3_add(m3_outer(g_u_a, g_v_b), m3_outer(g_v_a, g_u_b)), c_uv));
        h = m3_add(h, m3_scale(m3_outer(g_s_a, g_s_b), ks));

        double geo = suu_psd * bu[slot] * bu[b] + svv_psd * bv[slot] * bv[b];
        if (b == slot && geo > 0.0) {
            h = m3_add(h, m3_diag(geo));
        }
        h = m3_scale(h, area);

        // StiffGIPC C^2 clamped cubic inexact I_5 strain-limiting term:
        // Psi_SL^u = lambda' * area * max(s_u - s_max^u, 0)^3
        if (use_i5 && i5_weight > 0.0) {
            double su = d3_norm(fu);
            double smax_u = 1.0 + fmax((double)c.strain_limit_u, 1e-4);
            if (su > smax_u && su > 1e-12) {
                double ex = su - smax_u;
                double lam = i5_weight * area;
                D3 dir_u = d3_scale(fu, 1.0 / su);
                if (b == slot) {
                    *out_g = d3_add(*out_g, d3_scale(dir_u, 3.0 * lam * ex * ex * bu[slot]));
                }
                double c_par = 6.0 * lam * ex;
                double c_perp = 3.0 * lam * ex * ex / su;
                M3 uu = m3_outer(dir_u, dir_u);
                M3 p_perp = m3_sub(m3_diag(1.0), uu);
                M3 d2_fu = m3_add(m3_scale(uu, c_par), m3_scale(p_perp, c_perp));
                h = m3_add(h, m3_scale(d2_fu, bu[slot] * bu[b]));
            }
            double sv = d3_norm(fv);
            double smax_v = 1.0 + fmax((double)c.strain_limit_v, 1e-4);
            if (sv > smax_v && sv > 1e-12) {
                double ex = sv - smax_v;
                double lam = i5_weight * area;
                D3 dir_v = d3_scale(fv, 1.0 / sv);
                if (b == slot) {
                    *out_g = d3_add(*out_g, d3_scale(dir_v, 3.0 * lam * ex * ex * bv[slot]));
                }
                double c_par = 6.0 * lam * ex;
                double c_perp = 3.0 * lam * ex * ex / sv;
                M3 vv = m3_outer(dir_v, dir_v);
                M3 p_perp = m3_sub(m3_diag(1.0), vv);
                M3 d2_fv = m3_add(m3_scale(vv, c_par), m3_scale(p_perp, c_perp));
                h = m3_add(h, m3_scale(d2_fv, bv[slot] * bv[b]));
            }
        }

        out_h_off[b] = h;
    }
    *out_h_diag = project_sym_3x3_spd_dev(out_h_off[slot], 0.0);
}

// Kernel 1: Precompute per-vertex diagonal 3x3 Hessian inverses H_jj^{-1} for local Schur relaxation.
extern "C" __global__ void avbd_precompute_diag_hessian_inv_kernel(
    uint32_t n_verts,
    const float* __restrict__ pos_xyz,
    const float* __restrict__ inv_mass,
    const TriStvkConstraintPod* __restrict__ tris,
    const uint32_t* __restrict__ v_tri_offsets,
    const uint32_t* __restrict__ v_tri_indices,
    const SeamConstraintPod* __restrict__ seams,
    const uint32_t* __restrict__ v_seam_offsets,
    const uint32_t* __restrict__ v_seam_indices,
    const float* __restrict__ seam_beta,
    float h_dt,
    float gamma_r_over_h,
    SolverParadigmPod cfg,
    float* __restrict__ out_diag_h_inv_9
) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= n_verts) return;

    double w = (double)inv_mass[vi];
    if (w <= 0.0) {
        for (int k = 0; k < 9; ++k) out_diag_h_inv_9[9u * vi + k] = 0.0f;
        return;
    }

    double m_i = 1.0 / w;
    double inv_h2 = 1.0 / fmax((double)h_dt * (double)h_dt, 1e-12);
    M3 h_ii = m3_diag(m_i * inv_h2);
    M3 h_elastic = m3_zero();

    bool use_i5 = (cfg.strain_model == 1u);
    double i5_w = (double)cfg.i5_strain_weight;

    uint32_t t_start = v_tri_offsets[vi];
    uint32_t t_end = v_tri_offsets[vi + 1u];
    for (uint32_t k = t_start; k < t_end; ++k) {
        const TriStvkConstraintPod tc = tris[v_tri_indices[k]];
        int slot = (tc.v[0] == vi) ? 0 : ((tc.v[1] == vi) ? 1 : 2);
        D3 g_dummy;
        M3 h_diag;
        M3 h_off[3];
        eval_tri_stvk_and_i5_slot(tc, pos_xyz, slot, use_i5, i5_w, &g_dummy, &h_diag, h_off);
        h_elastic = m3_add(h_elastic, h_diag);
    }

    h_ii = m3_add(h_ii, m3_scale(h_elastic, 1.0 + (double)gamma_r_over_h));

    uint32_t s_start = v_seam_offsets[vi];
    uint32_t s_end = v_seam_offsets[vi + 1u];
    for (uint32_t k = s_start; k < s_end; ++k) {
        uint32_t si = v_seam_indices[k];
        const SeamConstraintPod sc = seams[si];
        double beta = (double)seam_beta[si];
        if (sc.rest_len <= 1e-6f) {
            h_ii = m3_add(h_ii, m3_diag(beta));
        } else {
            D3 diff = d3_sub(d3_load(pos_xyz, sc.v_a), d3_load(pos_xyz, sc.v_b));
            double dist = d3_norm(diff);
            D3 dir = (dist > 1e-12) ? d3_scale(diff, 1.0 / dist) : d3_make(1.0, 0.0, 0.0);
            h_ii = m3_add(h_ii, m3_scale(m3_outer(dir, dir), beta));
        }
    }

    M3 h_spd = project_sym_3x3_spd_dev(h_ii, 0.25 * m_i * inv_h2);
    M3 h_inv;
    if (!inv_sym_3x3_dev(h_spd, &h_inv)) {
        h_inv = m3_zero();
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            out_diag_h_inv_9[9u * vi + 3u * r + c] = (float)h_inv.m[r][c];
}

// Kernel 2: Conflict-free colored AVBD + Local Schur Relaxation + Cubic I_5 vertex block sweep.
extern "C" __global__ void avbd_schur_vertex_color_sweep_kernel(
    const uint32_t* __restrict__ color_verts,
    uint32_t color_count,
    float* __restrict__ pos_xyz,
    const float* __restrict__ prev_pos_xyz,
    const float* __restrict__ inertia_y_xyz,
    const float* __restrict__ x_prev_iter_xyz,
    const float* __restrict__ inv_mass,
    const float* __restrict__ diag_h_inv_9,
    const TriStvkConstraintPod* __restrict__ tris,
    const uint32_t* __restrict__ v_tri_offsets,
    const uint32_t* __restrict__ v_tri_indices,
    const SeamConstraintPod* __restrict__ seams,
    const uint32_t* __restrict__ v_seam_offsets,
    const uint32_t* __restrict__ v_seam_indices,
    const float* __restrict__ seam_dual_xyz,
    const float* __restrict__ seam_beta,
    const float* __restrict__ contact_grad_xyz,
    const float* __restrict__ contact_hess_9,
    float h_dt,
    float gamma_r_over_h,
    float cheb_omega,
    SolverParadigmPod cfg
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= color_count) return;

    uint32_t vi = color_verts[tid];
    double w = (double)inv_mass[vi];
    if (w <= 0.0) return;

    double m_i = 1.0 / w;
    double inv_h2 = 1.0 / fmax((double)h_dt * (double)h_dt, 1e-12);
    double min_eig = 0.25 * m_i * inv_h2;
    double schur_w = fmin(fmax((double)cfg.schur_relaxation, 0.0), 0.98);
    bool use_i5 = (cfg.strain_model == 1u);
    double i5_w = (double)cfg.i5_strain_weight;

    D3 xi = d3_load(pos_xyz, vi);
    D3 x_n = d3_load(prev_pos_xyz, vi);
    D3 yi = d3_load(inertia_y_xyz, vi);

    D3 g_i = d3_scale(d3_sub(xi, yi), m_i * inv_h2);
    M3 h_ii = m3_diag(m_i * inv_h2);
    M3 h_elastic = m3_zero();
    M3 schur_corr = m3_zero();

    // 1. Incident triangles (StVK + StiffGIPC cubic I_5 + Schur off-diagonal blocks)
    uint32_t t_start = v_tri_offsets[vi];
    uint32_t t_end = v_tri_offsets[vi + 1u];
    for (uint32_t k = t_start; k < t_end; ++k) {
        const TriStvkConstraintPod tc = tris[v_tri_indices[k]];
        int slot = (tc.v[0] == vi) ? 0 : ((tc.v[1] == vi) ? 1 : 2);
        D3 g_t;
        M3 h_diag;
        M3 h_off[3];
        eval_tri_stvk_and_i5_slot(tc, pos_xyz, slot, use_i5, i5_w, &g_t, &h_diag, h_off);
        g_i = d3_add(g_i, g_t);
        h_elastic = m3_add(h_elastic, h_diag);

        if (schur_w > 0.0) {
            for (int b = 0; b < 3; ++b) {
                if (b == slot) continue;
                uint32_t vj = tc.v[b];
                if (inv_mass[vj] <= 0.0f) continue;
                M3 h_jj_inv;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        h_jj_inv.m[r][c] = (double)diag_h_inv_9[9u * vj + 3u * r + c];
                M3 hij = h_off[b];
                schur_corr = m3_add(schur_corr, m3_mul(m3_mul(hij, h_jj_inv), m3_transpose(hij)));
            }
        }
    }

    // Local Rayleigh damping: (gamma_R / h) * H_elastic * (x_i - x_i^n)
    g_i = d3_add(g_i, d3_scale(m3_mul_vec(h_elastic, d3_sub(xi, x_n)), (double)gamma_r_over_h));
    h_ii = m3_add(h_ii, m3_scale(h_elastic, 1.0 + (double)gamma_r_over_h));

    // 2. AVBD seam constraints with dual multipliers & adaptive penalties
    uint32_t s_start = v_seam_offsets[vi];
    uint32_t s_end = v_seam_offsets[vi + 1u];
    for (uint32_t k = s_start; k < s_end; ++k) {
        uint32_t si = v_seam_indices[k];
        const SeamConstraintPod sc = seams[si];
        double beta = (double)seam_beta[si];
        D3 dual = d3_load(seam_dual_xyz, si);
        D3 pa = d3_load(pos_xyz, sc.v_a);
        D3 pb = d3_load(pos_xyz, sc.v_b);
        D3 diff = d3_sub(pa, pb);
        bool is_a = (sc.v_a == vi);
        uint32_t vj = is_a ? sc.v_b : sc.v_a;

        if (sc.rest_len <= 1e-6f) {
            D3 f_a = d3_add(dual, d3_scale(diff, beta));
            g_i = is_a ? d3_add(g_i, f_a) : d3_sub(g_i, f_a);
            h_ii = m3_add(h_ii, m3_diag(beta));
            if (schur_w > 0.0 && inv_mass[vj] > 0.0f) {
                M3 h_jj_inv;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        h_jj_inv.m[r][c] = (double)diag_h_inv_9[9u * vj + 3u * r + c];
                schur_corr = m3_add(schur_corr, m3_scale(h_jj_inv, beta * beta));
            }
        } else {
            double dist = d3_norm(diff);
            D3 dir = (dist > 1e-12) ? d3_scale(diff, 1.0 / dist) : d3_make(1.0, 0.0, 0.0);
            double c_val = dist - (double)sc.rest_len;
            double lam_n = d3_dot(dual, dir);
            double mag = lam_n + beta * c_val;
            D3 f_a = d3_scale(dir, mag);
            g_i = is_a ? d3_add(g_i, f_a) : d3_sub(g_i, f_a);
            M3 nn = m3_outer(dir, dir);
            M3 h_s = m3_scale(nn, beta);
            if (dist > 1e-12 && mag > 0.0) {
                h_s = m3_add(h_s, m3_scale(m3_sub(m3_diag(1.0), nn), mag / dist));
            }
            h_ii = m3_add(h_ii, h_s);
        }
    }

    // 3. Contact barrier / CCD / long-range vertex terms accumulated by contact_barrier_ccd.cu
    if (contact_grad_xyz && contact_hess_9) {
        g_i = d3_add(g_i, d3_load(contact_grad_xyz, vi));
        M3 hc;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                hc.m[r][c] = (double)contact_hess_9[9u * vi + 3u * r + c];
        h_ii = m3_add(h_ii, hc);
    }

    // 4. Local Schur complement S_ii in the whitened H_ii^{1/2} metric (Ostrowski-safe SPD floor
    //    lambda_min(S_ii) >= 0.25 * m_i / h^2), mirroring CPU avbd.rs exactly.
    M3 s_ii;
    if (schur_w > 0.0) {
        M3 h_spd = project_sym_3x3_spd_dev(h_ii, min_eig);
        double h_evals[3];
        M3 v_mat;
        sym_3x3_eigen_dev(h_spd, h_evals, &v_mat);
        M3 h_half = m3_zero();
        M3 h_inv_half = m3_zero();
        for (int k = 0; k < 3; ++k) {
            double lam = fmax(h_evals[k], min_eig);
            double s_pos = sqrt(lam);
            double s_inv = 1.0 / s_pos;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double outer = v_mat.m[r][k] * v_mat.m[c][k];
                    h_half.m[r][c] += s_pos * outer;
                    h_inv_half.m[r][c] += s_inv * outer;
                }
            }
        }
        M3 c_spd = project_sym_3x3_spd_dev(schur_corr, 0.0);
        M3 c_tilde = m3_sym(m3_mul(m3_mul(h_inv_half, c_spd), h_inv_half));
        double mu_evals[3];
        M3 u_mat;
        sym_3x3_eigen_dev(c_tilde, mu_evals, &u_mat);
        double omega_cap = fmin(fmax(0.48 * schur_w, 0.0), 0.46);
        M3 inner = m3_zero();
        for (int k = 0; k < 3; ++k) {
            double mu_raw = fmax(mu_evals[k], 0.0);
            double mu_eff = mu_raw / (1.0 + mu_raw);
            double scale_k = fmin(fmax(1.0 - omega_cap * mu_eff, 0.54), 1.0);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inner.m[r][c] += scale_k * u_mat.m[r][k] * u_mat.m[c][k];
                }
            }
        }
        M3 s_raw = m3_sym(m3_mul(m3_mul(h_half, inner), h_half));
        s_ii = project_sym_3x3_spd_dev(s_raw, min_eig);
    } else {
        s_ii = project_sym_3x3_spd_dev(h_ii, min_eig);
    }

    M3 s_inv;
    if (!inv_sym_3x3_dev(s_ii, &s_inv)) return;

    D3 dx = m3_mul_vec(s_inv, d3_scale(g_i, -1.0));
    double step_len = d3_norm(dx);
    if (step_len > 0.08) {
        dx = d3_scale(dx, 0.08 / step_len);
    }
    D3 x_new = d3_add(xi, dx);

    // Optional Chebyshev relaxation across color sweeps
    double om = (double)cheb_omega;
    if (x_prev_iter_xyz && fabs(om - 1.0) > 1e-6) {
        D3 x_old = d3_load(x_prev_iter_xyz, vi);
        x_new = d3_add(d3_scale(x_new, om), d3_scale(x_old, 1.0 - om));
    }

    if (isfinite(x_new.x) && isfinite(x_new.y) && isfinite(x_new.z)) {
        d3_store(pos_xyz, vi, x_new);
    }
}

// Kernel 3: AVBD dual multiplier & adaptive penalty update for seam constraints.
extern "C" __global__ void avbd_update_duals_kernel(
    uint32_t n_seams,
    const SeamConstraintPod* __restrict__ seams,
    const float* __restrict__ pos_xyz,
    float* __restrict__ seam_dual_xyz,
    float* __restrict__ seam_beta,
    uint32_t is_warm_start_decay,
    SolverParadigmPod cfg
) {
    uint32_t si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_seams) return;

    if (is_warm_start_decay) {
        double gamma = fmin(fmax((double)cfg.avbd_gamma, 0.0), 1.0);
        double b0 = fmax((double)cfg.avbd_beta_init, 1.0);
        D3 dual = d3_load(seam_dual_xyz, si);
        d3_store(seam_dual_xyz, si, d3_scale(dual, gamma));
        double beta = (double)seam_beta[si];
        seam_beta[si] = (float)fmax(b0, gamma * beta);
        return;
    }

    const SeamConstraintPod sc = seams[si];
    D3 pa = d3_load(pos_xyz, sc.v_a);
    D3 pb = d3_load(pos_xyz, sc.v_b);
    D3 diff = d3_sub(pa, pb);
    D3 dual = d3_load(seam_dual_xyz, si);
    double beta = (double)seam_beta[si];
    double beta_max = fmax((double)cfg.avbd_beta_max, (double)cfg.avbd_beta_init);

    if (sc.rest_len <= 1e-6f) {
        dual = d3_add(dual, d3_scale(diff, beta));
        if (d3_norm(diff) > 1e-5) {
            beta = fmin(beta * 1.5, beta_max);
        }
    } else {
        double dist = d3_norm(diff);
        D3 dir = (dist > 1e-12) ? d3_scale(diff, 1.0 / dist) : d3_make(1.0, 0.0, 0.0);
        double c_val = dist - (double)sc.rest_len;
        dual = d3_add(dual, d3_scale(dir, beta * c_val));
        if (fabs(c_val) > 1e-4) {
            beta = fmin(beta * 1.5, beta_max);
        }
    }

    d3_store(seam_dual_xyz, si, dual);
    seam_beta[si] = (float)beta;
}
