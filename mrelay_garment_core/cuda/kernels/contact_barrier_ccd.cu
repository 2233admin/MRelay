#include "../include/garment_pod.cuh"
#include <math.h>
#include <stdint.h>

// 2025-2026 Penetration-Free & Differentiable Contact GPU Kernels for MRelay Garment Core v0.3.0:
// - Mode 1: BarrierFilteredThickness (Gomez-Nogales et al. 2025 biphasic IPC barrier)
// - Mode 2: BarrierFreeCcd (Zheng, Luo & Li 2026 conservative CCD TOI + AVBD inequality duals)
//           + Lagged IPC Coulomb Friction (You, Zheng & Li 2026)
// - Mode 3: LongRangeSmoothDiff (Ye et al. ICLR 2026 C^2 long-range contact potential)

struct C3 {
    double x, y, z;
};

__device__ __forceinline__ C3 c3_make(double x, double y, double z) {
    C3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

__device__ __forceinline__ C3 c3_load(const float* p, uint32_t i) {
    return c3_make((double)p[3u * i], (double)p[3u * i + 1u], (double)p[3u * i + 2u]);
}

__device__ __forceinline__ void c3_store(float* p, uint32_t i, C3 v) {
    p[3u * i] = (float)v.x;
    p[3u * i + 1u] = (float)v.y;
    p[3u * i + 2u] = (float)v.z;
}

__device__ __forceinline__ C3 c3_add(C3 a, C3 b) { return c3_make(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ C3 c3_sub(C3 a, C3 b) { return c3_make(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ C3 c3_scale(C3 a, double s) { return c3_make(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ double c3_dot(C3 a, C3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double c3_norm2(C3 a) { return c3_dot(a, a); }
__device__ __forceinline__ double c3_norm(C3 a) { return sqrt(c3_norm2(a)); }
__device__ __forceinline__ C3 c3_cross(C3 a, C3 b) {
    return c3_make(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

// Gomez-Nogales et al. 2025 Biphasic IPC Barrier:
// b(d, dhat, eta) = -((d - eta) - (dhat - eta))^2 * ln((d - eta) / (dhat - eta))
// with initial-overlap safeguard clamping (d - eta) >= eps_core.
__device__ __forceinline__ void eval_biphasic_ipc_barrier_dev(
    double d,
    double dhat,
    double eta,
    double* out_e,
    double* out_gp,
    double* out_hpp
) {
    double gap = dhat - eta;
    if (gap <= 1e-12 || d >= dhat) {
        *out_e = 0.0;
        *out_gp = 0.0;
        *out_hpp = 0.0;
        return;
    }
    double eps_core = fmax(1e-6, 0.02 * gap);
    double u = d - eta;
    if (u >= eps_core) {
        double dm = u - gap;
        double ratio = u / gap;
        double ln_r = log(ratio);
        *out_e = -(dm * dm) * ln_r;
        *out_gp = -2.0 * dm * ln_r - (dm * dm) / u;
        *out_hpp = -2.0 * ln_r - 4.0 * dm / u + (dm * dm) / (u * u);
    } else {
        // C^2 quadratic continuation for initially overlapping pairs pushing outward
        double u0 = eps_core;
        double dm0 = u0 - gap;
        double ln0 = log(u0 / gap);
        double b0 = -(dm0 * dm0) * ln0;
        double bp0 = -2.0 * dm0 * ln0 - (dm0 * dm0) / u0;
        double bpp0 = fmax(-2.0 * ln0 - 4.0 * dm0 / u0 + (dm0 * dm0) / (u0 * u0), 1.0);
        double du = u - u0;
        *out_e = b0 + bp0 * du + 0.5 * bpp0 * du * du;
        *out_gp = bp0 + bpp0 * du;
        *out_hpp = bpp0;
    }
}

// Ye et al. ICLR 2026 C^2-continuous non-prehensile long-range contact potential.
__device__ __forceinline__ void eval_long_range_smooth_dev(
    double d,
    double dhat,
    double sigma,
    double* out_e,
    double* out_gp,
    double* out_hpp
) {
    double s = fmax(sigma, dhat + 1e-4);
    double core = 0.0;
    double core_p = 0.0;
    double core_pp = 0.0;
    if (d < dhat) {
        double pen = dhat - d;
        core = 0.5 * pen * pen * pen / fmax(dhat, 1e-6);
        core_p = -1.5 * pen * pen / fmax(dhat, 1e-6);
        core_pp = 3.0 * pen / fmax(dhat, 1e-6);
    }
    double tail = 0.0;
    double tail_p = 0.0;
    double tail_pp = 0.0;
    if (d < s) {
        double t = (s - fmax(d, 0.0)) / s;
        double t2 = t * t;
        double scale_lr = 0.05 * s * s;
        tail = scale_lr * t2 * t;
        tail_p = -3.0 * scale_lr * t2 / s;
        tail_pp = 6.0 * scale_lr * t / (s * s);
    }
    *out_e = core + tail;
    *out_gp = core_p + tail_p;
    *out_hpp = fmax(core_pp + tail_pp, 0.0);
}

// Closest point on triangle (a, b, c) to query point p.
__device__ __forceinline__ C3 closest_point_on_triangle_dev(C3 p, C3 a, C3 b, C3 c) {
    C3 ab = c3_sub(b, a);
    C3 ac = c3_sub(c, a);
    C3 ap = c3_sub(p, a);
    double d1 = c3_dot(ab, ap), d2 = c3_dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    C3 bp = c3_sub(p, b);
    double d3 = c3_dot(ab, bp), d4 = c3_dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / fmax(d1 - d3, 1e-18);
        return c3_add(a, c3_scale(ab, v));
    }

    C3 cp = c3_sub(p, c);
    double d5 = c3_dot(ab, cp), d6 = c3_dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / fmax(d2 - d6, 1e-18);
        return c3_add(a, c3_scale(ac, w));
    }

    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / fmax((d4 - d3) + (d5 - d6), 1e-18);
        return c3_add(b, c3_scale(c3_sub(c, b), w));
    }

    double denom = 1.0 / fmax(va + vb + vc, 1e-18);
    double v = vb * denom;
    double w = vc * denom;
    return c3_add(a, c3_add(c3_scale(ab, v), c3_scale(ac, w)));
}

// Conservative point-triangle CCD TOI via adaptive bisection over linear trajectory p0 -> p1.
__device__ __forceinline__ double point_static_triangle_ccd_toi_dev(
    C3 p0,
    C3 p1,
    C3 a,
    C3 b,
    C3 c,
    double thickness
) {
    C3 disp = c3_sub(p1, p0);
    double len = c3_norm(disp);
    if (len < 1e-12) return 1.0;

    C3 q0 = closest_point_on_triangle_dev(p0, a, b, c);
    double d0 = c3_norm(c3_sub(p0, q0));
    if (d0 <= thickness) return 0.0;

    // Conservative Lipschitz march / bisection
    double t = 0.0;
    for (int iter = 0; iter < 16; ++iter) {
        C3 pt = c3_add(p0, c3_scale(disp, t));
        C3 qt = closest_point_on_triangle_dev(pt, a, b, c);
        double dt_dist = c3_norm(c3_sub(pt, qt)) - thickness;
        if (dt_dist <= 1e-6) {
            return fmax(0.0, t * 0.95);
        }
        double step = dt_dist / len;
        if (t + step >= 1.0) return 1.0;
        t += 0.9 * step;
    }
    return fmin(fmax(t, 0.0), 1.0);
}

// Per-contact active record for GPU contact kernels (48 bytes, 4-byte aligned).
struct ActiveContactPod {
    uint32_t cloth_v;
    uint32_t is_self;
    float nx, ny, nz;
    float qx, qy, qz;
    float lambda_n;
    float beta_n;
    float rest_gap;
    float _pad;
};

// Kernel 1: Accumulate BarrierFilteredThickness / BarrierFreeCcd / LongRangeSmoothDiff
// normal + lagged IPC Coulomb friction gradients and SPD 3x3 Hessian blocks per cloth vertex.
extern "C" __global__ void contact_barrier_vertex_block_kernel(
    uint32_t n_contacts,
    const ActiveContactPod* __restrict__ contacts,
    const float* __restrict__ pos_xyz,
    const float* __restrict__ prev_pos_xyz,
    const float* __restrict__ inv_mass,
    float h_dt,
    float mu,
    float contact_stiffness,
    SolverParadigmPod cfg,
    float* __restrict__ out_contact_grad_xyz,
    float* __restrict__ out_contact_hess_9
) {
    uint32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_contacts) return;

    const ActiveContactPod c = contacts[ci];
    uint32_t vi = c.cloth_v;
    double w = (double)inv_mass[vi];
    if (w <= 0.0) return;

    C3 x = c3_load(pos_xyz, vi);
    C3 x_prev = c3_load(prev_pos_xyz, vi);
    C3 n = c3_make((double)c.nx, (double)c.ny, (double)c.nz);
    C3 q = c3_make((double)c.qx, (double)c.qy, (double)c.qz);

    double d = c3_dot(c3_sub(x, q), n);
    double dhat = fmax((double)cfg.barrier_dhat_m, 1e-4);
    double eta = fmin(fmax((double)cfg.barrier_eta_m, 0.0), 0.9 * dhat);
    double kappa = fmax((double)contact_stiffness, 1.0) * (1.0 / w) / fmax((double)h_dt * (double)h_dt, 1e-12);

    double gp = 0.0;
    double hpp = 0.0;
    double lambda_eff = fmax((double)c.lambda_n, 0.0);

    if (cfg.contact_mode == 1u) {
        // BarrierFilteredThickness (Gomez-Nogales et al. 2025)
        double e_b, bp, bpp;
        eval_biphasic_ipc_barrier_dev(d, dhat, eta, &e_b, &bp, &bpp);
        double scale_b = kappa * 1e-3 / fmax((dhat - eta) * (dhat - eta), 1e-10);
        gp = scale_b * bp;
        hpp = scale_b * fmax(bpp, 0.0);
        lambda_eff = fmax(lambda_eff, -gp);
    } else if (cfg.contact_mode == 2u) {
        // BarrierFreeCcd (Zheng, Luo & Li 2026): AVBD inequality contact
        double gap = d - eta;
        double beta = fmax((double)c.beta_n, (double)cfg.avbd_beta_init);
        double lam_trial = fmax(0.0, (double)c.lambda_n - beta * gap);
        if (lam_trial > 0.0) {
            gp = -lam_trial;
            hpp = beta;
            lambda_eff = lam_trial;
        }
    } else if (cfg.contact_mode == 3u) {
        // LongRangeSmoothDiff (Ye et al. ICLR 2026)
        double e_lr, lrp, lrpp;
        eval_long_range_smooth_dev(d, dhat, (double)cfg.long_range_sigma_m, &e_lr, &lrp, &lrpp);
        double scale_lr = kappa * 1e-2 / fmax(dhat, 1e-5);
        gp = scale_lr * lrp;
        hpp = scale_lr * fmax(lrpp, 0.0);
        lambda_eff = fmax(lambda_eff, -gp);
    }

    // Normal gradient & SPD Hessian block: gp * n, hpp * (n n^T)
    C3 g_tot = c3_scale(n, gp);
    double h_mat[3][3];
    double nv[3] = {n.x, n.y, n.z};
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col)
            h_mat[r][col] = hpp * nv[r] * nv[col];

    // Lagged IPC Coulomb friction (You, Zheng & Li 2026): g_f = mu * lambda_n * f1(v_t)
    if (mu > 0.0 && lambda_eff > 0.0) {
        C3 dx = c3_sub(x, x_prev);
        C3 dx_n = c3_scale(n, c3_dot(dx, n));
        C3 dx_t = c3_sub(dx, dx_n);
        double vt_norm = c3_norm(dx_t) / fmax((double)h_dt, 1e-8);
        double eps_v = 1e-3;
        double f_lim = (double)mu * lambda_eff;
        if (vt_norm > 1e-12) {
            double s_f = (vt_norm >= eps_v) ? (f_lim / vt_norm) : (f_lim / eps_v);
            double coeff = s_f / fmax((double)h_dt, 1e-8);
            g_tot = c3_add(g_tot, c3_scale(dx_t, coeff));
            // Tangent projector T = I - n n^T
            for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                    double t_rc = ((r == col) ? 1.0 : 0.0) - nv[r] * nv[col];
                    h_mat[r][col] += coeff * t_rc;
                }
            }
        }
    }

    atomicAdd(&out_contact_grad_xyz[3u * vi + 0u], (float)g_tot.x);
    atomicAdd(&out_contact_grad_xyz[3u * vi + 1u], (float)g_tot.y);
    atomicAdd(&out_contact_grad_xyz[3u * vi + 2u], (float)g_tot.z);
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col)
            atomicAdd(&out_contact_hess_9[9u * vi + 3u * r + col], (float)h_mat[r][col]);
}

// Kernel 2: Conservative point-triangle CCD TOI trajectory clamp against body triangles.
extern "C" __global__ void contact_ccd_toi_clamp_kernel(
    uint32_t n_verts,
    float* __restrict__ pos_xyz,
    const float* __restrict__ prev_pos_xyz,
    const float* __restrict__ inv_mass,
    const float* __restrict__ body_verts_xyz,
    const uint32_t* __restrict__ body_tris,
    uint32_t n_body_tris,
    SolverParadigmPod cfg,
    float* __restrict__ out_min_toi
) {
    uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= n_verts || inv_mass[vi] <= 0.0f) return;

    C3 p0 = c3_load(prev_pos_xyz, vi);
    C3 p1 = c3_load(pos_xyz, vi);
    double thickness = fmax((double)cfg.barrier_eta_m, 1e-4);
    double min_toi = 1.0;

    for (uint32_t ti = 0; ti < n_body_tris; ++ti) {
        C3 a = c3_load(body_verts_xyz, body_tris[3u * ti + 0u]);
        C3 b = c3_load(body_verts_xyz, body_tris[3u * ti + 1u]);
        C3 c = c3_load(body_verts_xyz, body_tris[3u * ti + 2u]);
        double toi = point_static_triangle_ccd_toi_dev(p0, p1, a, b, c, thickness);
        if (toi < min_toi) min_toi = toi;
    }

    if (min_toi < 1.0) {
        C3 clamped = c3_add(p0, c3_scale(c3_sub(p1, p0), min_toi));
        c3_store(pos_xyz, vi, clamped);
    }
    if (out_min_toi) {
        out_min_toi[vi] = (float)min_toi;
    }
}

// Kernel 3: Update AVBD contact inequality multipliers (lambda_c >= 0) and adaptive penalties.
extern "C" __global__ void contact_update_inequality_duals_kernel(
    uint32_t n_contacts,
    ActiveContactPod* __restrict__ contacts,
    const float* __restrict__ pos_xyz,
    SolverParadigmPod cfg
) {
    uint32_t ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_contacts) return;

    ActiveContactPod c = contacts[ci];
    C3 x = c3_load(pos_xyz, c.cloth_v);
    C3 n = c3_make((double)c.nx, (double)c.ny, (double)c.nz);
    C3 q = c3_make((double)c.qx, (double)c.qy, (double)c.qz);

    double d = c3_dot(c3_sub(x, q), n);
    double gap = d - (double)cfg.barrier_eta_m;
    double beta = fmax((double)c.beta_n, (double)cfg.avbd_beta_init);
    double beta_max = fmax((double)cfg.avbd_beta_max, (double)cfg.avbd_beta_init);

    double lam_new = fmax(0.0, (double)c.lambda_n - beta * gap);
    if (gap < -1e-5) {
        beta = fmin(beta * 1.5, beta_max);
    }
    c.lambda_n = (float)lam_new;
    c.beta_n = (float)beta;
    contacts[ci] = c;
}
