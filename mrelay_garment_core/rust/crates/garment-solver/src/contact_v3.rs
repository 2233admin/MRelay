//! 2025–2026 Penetration-Free Thickened & Differentiable Contact Suite:
//! - `BarrierFilteredThickness`: Biphasic IPC barrier `b(d - eta, d_hat - eta)` with stencil-neighbor
//!   filtering and smooth initial-overlap safeguard (Gomez-Nogales et al. 2025).
//! - `BarrierFreeCcd`: Conservative point-triangle CCD TOI via bisection/cubic root bracketing +
//!   AVBD inequality multipliers (`lambda_c >= 0`) + lagged IPC Coulomb friction
//!   (Zheng, Luo & Li 2026; You, Zheng & Li 2026).
//! - `LongRangeSmoothDiff`: `C^2`-continuous non-prehensile long-range contact potential
//!   `phi_LR(d; d_hat, sigma)` with non-vanishing gradient up to distance `sigma` (Ye et al. ICLR 2026).

use crate::lbvh::{Aabb, MortonLbvh, closest_point_on_triangle};
use crate::math::{
    Mat3d, Vec3d, add, add3d, cross3d, dot, dot3d, mat3_add, mat3_diag, mat3_outer, mat3_scale,
    mat3_sub, mat3_zero, norm, norm2, norm3d, scale, scale3d, sub, sub3d, v3_from_f32,
};
use garment_ir::{ContactBarrierMode, SolverConfigV3, SolverParamsPod};
use rayon::prelude::*;
use std::collections::HashMap;

/// Active contact constraint entry attached to a cloth vertex.
#[derive(Debug, Clone, Copy)]
pub struct ActiveContact {
    pub cloth_v: usize,
    pub target_id: u32,
    pub is_self: bool,
    pub tri_verts: [u32; 3],
    pub bary: [f32; 3],
    /// Closest point on the opposing triangle (in current configuration).
    pub closest_pt: Vec3d,
    /// Unit outward contact normal pointing from obstacle toward cloth vertex.
    pub normal: Vec3d,
    /// Signed separation distance `d` (negative if penetrating).
    pub signed_dist: f64,
    /// Minimum required separation offset (for CCD / inequality mode).
    pub min_sep: f64,
    /// Persistent AVBD contact inequality multiplier `lambda_c >= 0` (also used as lagged normal force).
    pub lambda_n: f64,
    /// Persistent AVBD contact penalty `beta_c`.
    pub beta: f64,
}

/// Persistent contact dual-multiplier state across AVBD iterations and substeps.
#[derive(Debug, Clone, Default)]
pub struct ContactV3State {
    /// Keyed by `(cloth_v, is_self, target_id)` -> `(lambda_n, beta)`.
    pub dual_cache: HashMap<(u32, bool, u32), (f64, f64)>,
    /// Active contacts for the current substep.
    pub active_contacts: Vec<ActiveContact>,
    /// Per-vertex index slice into `active_contacts` (CSR offsets, len = n_verts + 1).
    pub vert_contact_offsets: Vec<usize>,
    /// Contact indices sorted by `cloth_v`.
    pub vert_contact_indices: Vec<usize>,
    /// Number of BVH buffer overflows observed in the latest detection pass.
    pub overflow_count: u32,
    /// Number of layer inversions / self-penetrations observed.
    pub self_penetrations: u32,
}

impl ContactV3State {
    /// Warm-start decay of dual multipliers at the beginning of a substep.
    pub fn warm_start_decay(&mut self, gamma: f64, beta_init: f64) {
        self.dual_cache.retain(|_, (lam, beta)| {
            *lam *= gamma;
            *beta = (*beta * gamma).max(beta_init);
            *lam > 1e-12
        });
    }

    /// Rebuild per-vertex CSR lookup for fast `O(deg)` lookup inside colored AVBD sweeps.
    pub fn rebuild_csr(&mut self, n_verts: usize) {
        self.vert_contact_offsets.clear();
        self.vert_contact_offsets.resize(n_verts + 1, 0);
        for c in &self.active_contacts {
            if c.cloth_v < n_verts {
                self.vert_contact_offsets[c.cloth_v + 1] += 1;
            }
        }
        for i in 0..n_verts {
            self.vert_contact_offsets[i + 1] += self.vert_contact_offsets[i];
        }
        let total = self.vert_contact_offsets[n_verts];
        self.vert_contact_indices.clear();
        self.vert_contact_indices.resize(total, 0);
        let mut cursor = self.vert_contact_offsets.clone();
        for (ci, c) in self.active_contacts.iter().enumerate() {
            if c.cloth_v < n_verts {
                let slot = cursor[c.cloth_v];
                self.vert_contact_indices[slot] = ci;
                cursor[c.cloth_v] += 1;
            }
        }
    }

    /// Slice of contact indices incident to vertex `vi`.
    #[inline]
    pub fn contacts_for_vertex(&self, vi: usize) -> &[usize] {
        if vi + 1 >= self.vert_contact_offsets.len() {
            return &[];
        }
        let s = self.vert_contact_offsets[vi];
        let e = self.vert_contact_offsets[vi + 1];
        &self.vert_contact_indices[s..e]
    }
}

/// Evaluate Gomez-Nogales et al. (2025) biphasic IPC barrier:
/// `b(d, d_hat, eta) = -((d - eta) - (d_hat - eta))^2 * ln((d - eta) / (d_hat - eta))`
/// for `eta < d < d_hat`, with smooth `C^2` quadratic extension for `d <= eta + eps_core`
/// so initially overlapping configurations relax smoothly outward without NaN/Inf.
///
/// Returns `(b, b_prime, b_second)` with `b >= 0`, `b_prime <= 0`, `b_second >= 0`.
#[inline]
pub fn eval_biphasic_ipc_barrier(d: f64, d_hat: f64, eta: f64) -> (f64, f64, f64) {
    let s_hat = (d_hat - eta).max(1e-6);
    let s = d - eta;
    if s >= s_hat {
        return (0.0, 0.0, 0.0);
    }
    let eps_core = (0.05 * s_hat).max(1e-5);
    if s > eps_core {
        let ratio = s / s_hat;
        let ln_r = ratio.ln();
        let diff = s - s_hat;
        let b = -diff * diff * ln_r;
        let bp = -2.0 * diff * ln_r - (diff * diff) / s;
        let bpp = -2.0 * ln_r - 4.0 * diff / s + (diff * diff) / (s * s);
        (b.max(0.0), bp.min(0.0), bpp.max(0.0))
    } else {
        // C^2 quadratic Taylor continuation below s_0 = eps_core
        let s0 = eps_core;
        let ratio = s0 / s_hat;
        let ln_r = ratio.ln();
        let diff0 = s0 - s_hat;
        let b0 = -diff0 * diff0 * ln_r;
        let bp0 = -2.0 * diff0 * ln_r - (diff0 * diff0) / s0;
        let bpp0 = (-2.0 * ln_r - 4.0 * diff0 / s0 + (diff0 * diff0) / (s0 * s0)).max(1.0);
        let ds = s - s0; // <= 0
        let b = b0 + bp0 * ds + 0.5 * bpp0 * ds * ds;
        let bp = bp0 + bpp0 * ds;
        (b.max(0.0), bp.min(0.0), bpp0)
    }
}

/// Evaluate Ye et al. (ICLR 2026) `C^2`-continuous non-prehensile long-range contact potential
/// `phi_LR(d; d_hat, sigma)` with non-vanishing gradient up to distance `sigma > d_hat > 0`.
///
/// Combines:
/// - Smooth cubic long-range tail `(sigma - d)^3 / sigma` for `d < sigma` (`C^2` at `d = sigma`,
///   strictly negative derivative for all `d < sigma`), and
/// - Smooth cubic short-range core barrier `max(d_hat - d, 0)^3 / (3 * d_hat)` (`C^2` at `d = d_hat`)
///   to strongly prevent penetration while maintaining bounded gradients.
///
/// Returns `(phi, phi_prime, phi_second)` where `phi >= 0`, `phi_prime <= 0`, `phi_second >= 0`.
#[inline]
pub fn eval_long_range_smooth_contact(
    d: f64,
    d_hat: f64,
    sigma: f64,
    k_core: f64,
    k_long: f64,
) -> (f64, f64, f64) {
    let dh = d_hat.max(1e-5);
    let sig = sigma.max(dh * 1.5);
    if d >= sig {
        return (0.0, 0.0, 0.0);
    }

    // Long-range C^2 tail active for all d < sigma
    let u_lr = sig - d;
    let inv_sig = 1.0 / sig;
    let phi_lr = (k_long / 3.0) * (u_lr * u_lr * u_lr) * inv_sig;
    let dphi_lr = -k_long * (u_lr * u_lr) * inv_sig;
    let ddphi_lr = 2.0 * k_long * u_lr * inv_sig;

    // Short-range C^2 penetration-prevention core active for d < d_hat
    let (phi_c, dphi_c, ddphi_c) = if d < dh {
        let u_c = dh - d;
        let inv_dh = 1.0 / dh;
        let mut p = (k_core / 3.0) * (u_c * u_c * u_c) * inv_dh;
        let mut dp = -k_core * (u_c * u_c) * inv_dh;
        let mut ddp = 2.0 * k_core * u_c * inv_dh;
        if d < 0.0 {
            // Extra quadratic repulsion strictly inside surface (`C^1` at d=0, `C^2` elsewhere)
            let pen = -d;
            let k_in = k_core * 4.0;
            p += 0.5 * k_in * pen * pen;
            dp -= k_in * pen;
            ddp += k_in;
        }
        (p, dp, ddp)
    } else {
        (0.0, 0.0, 0.0)
    };

    (
        (phi_lr + phi_c).max(0.0),
        (dphi_lr + dphi_c).min(0.0),
        (ddphi_lr + ddphi_c).max(0.0),
    )
}

/// Evaluate lagged IPC Coulomb friction potential, gradient, and PSD 3x3 Hessian (You, Zheng & Li 2026).
/// `u_rel = x_i - x_i^n = h * v_{n+1}` is the vertex displacement over the substep.
/// Returns `(energy, grad_i, hess_ii)` where `-grad_i` opposes tangential velocity.
#[inline]
pub fn eval_lagged_ipc_friction(
    u_rel: Vec3d,
    normal: Vec3d,
    lambda_n: f64,
    mu: f64,
    eps_u: f64,
) -> (f64, Vec3d, Mat3d) {
    if lambda_n <= 1e-12 || mu <= 1e-8 {
        return (0.0, [0.0; 3], mat3_zero());
    }
    let eps = eps_u.max(1e-6);
    // Tangent projector T = I - n n^T
    let t_mat = mat3_sub(mat3_diag(1.0), mat3_outer(normal, normal, 1.0));
    let u_n = dot3d(u_rel, normal);
    let u_t = sub3d(u_rel, scale3d(normal, u_n));
    let u_norm = norm3d(u_t);
    let coeff = mu * lambda_n;

    if u_norm >= eps {
        // Sliding regime: g = mu * lambda_n * (u_t / ||u_t||)
        // Use the strictly SPD Majorization-Minimization (MM) tangent Hessian (coeff / ||u_t||) * T
        // so single-vertex VBD/AVBD Newton steps never overshoot u_t = 0 or oscillate tangentially.
        let inv_u = 1.0 / u_norm;
        let u_hat = scale3d(u_t, inv_u);
        let energy = coeff * (u_norm - eps / 3.0);
        let grad = scale3d(u_hat, coeff);
        let hess = mat3_scale(t_mat, coeff * inv_u);
        (energy, grad, hess)
    } else {
        // Smooth C^1 sticking regime: f1(u) = -u / eps^2 + 2 / eps, SPD majorizer H = (coeff * f1) * T
        let inv_eps = 1.0 / eps;
        let inv_eps2 = inv_eps * inv_eps;
        let f1 = (-u_norm * inv_eps2 + 2.0 * inv_eps).max(inv_eps);
        let energy =
            coeff * (-(u_norm * u_norm * u_norm) * inv_eps2 / 3.0 + u_norm * u_norm * inv_eps);
        let grad = scale3d(u_t, coeff * f1);
        let hess = mat3_scale(t_mat, coeff * f1);
        (energy, grad, hess)
    }
}

/// Conservative point vs static-triangle continuous collision detection (CCD) TOI via bisection.
/// Evaluates trajectory `p(t) = (1 - t) * p_prev + t * p_curr` for `t in [0, 1]` against
/// triangle `(a, b, c)` with minimum clearance radius `r_sep`.
/// Returns `Some((toi, closest_pt_at_toi, outward_normal))` if collision/penetration occurs.
pub fn point_static_triangle_ccd_toi(
    p_prev: [f32; 3],
    p_curr: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    r_sep: f32,
) -> Option<(f64, Vec3d, Vec3d)> {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let n_raw = crate::math::cross(ab, ac);
    let n_len = norm(n_raw);
    if n_len < 1e-10 {
        return None;
    }
    let face_n = scale(n_raw, 1.0 / n_len);
    let eval_signed_gap = |t: f32| -> (f32, [f32; 3], [f32; 3]) {
        let pt = add(scale(p_prev, 1.0 - t), scale(p_curr, t));
        let (cp, _, n) = closest_point_on_triangle(pt, a, b, c);
        let diff = sub(pt, cp);
        let d = norm(diff);
        let sgn = dot(diff, n);
        let signed_d = if sgn >= 0.0 { d } else { -d };
        let out_n = if sgn >= 0.0 && d > 1e-7 {
            scale(diff, 1.0 / d)
        } else {
            n
        };
        (signed_d - r_sep, cp, out_n)
    };

    // Quick plane-crossing check for fast tunneling
    let d_plane_prev = dot(sub(p_prev, a), face_n);
    let d_plane_curr = dot(sub(p_curr, a), face_n);

    // Bracket earliest root on [0, 1] via 8 uniform subintervals + exact plane crossing time
    let mut ts = [0.0_f32; 10];
    for (k, slot) in ts.iter_mut().enumerate().take(9) {
        *slot = (k as f32) / 8.0;
    }
    ts[9] = if (d_plane_prev - d_plane_curr).abs() > 1e-8 {
        ((d_plane_prev - r_sep) / (d_plane_prev - d_plane_curr)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    ts.sort_by(|x, y| x.total_cmp(y));

    let (mut g_lo, mut cp_lo, mut n_lo) = eval_signed_gap(ts[0]);
    if g_lo <= 0.0 {
        return Some((0.0, v3_from_f32(cp_lo), v3_from_f32(n_lo)));
    }
    let mut t_lo = ts[0];
    for &t_hi in &ts[1..] {
        let (g_hi, cp_hi, n_hi) = eval_signed_gap(t_hi);
        if g_hi <= 0.0 {
            // Bisect [t_lo, t_hi] for conservative TOI
            let mut a_t = t_lo;
            let mut b_t = t_hi;
            let mut best_cp = cp_hi;
            let mut best_n = n_hi;
            for _ in 0..16 {
                let mid = 0.5 * (a_t + b_t);
                let (gm, cpm, nm) = eval_signed_gap(mid);
                if gm <= 0.0 {
                    b_t = mid;
                    best_cp = cpm;
                    best_n = nm;
                } else {
                    a_t = mid;
                }
            }
            return Some((a_t as f64, v3_from_f32(best_cp), v3_from_f32(best_n)));
        }
        t_lo = t_hi;
        g_lo = g_hi;
        cp_lo = cp_hi;
        n_lo = n_hi;
    }
    let _ = (g_lo, cp_lo, n_lo);
    None
}

/// Conservative moving-point vs moving-triangle CCD TOI via cubic coplanarity bracketing + bisection.
/// Evaluates `f(t) = (p(t) - a(t)) . ((b(t) - a(t)) x (c(t) - a(t)))` (a cubic polynomial in `t`)
/// along linear trajectories from `prev` to `curr`, refining sign changes and proximity hits on `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn point_moving_triangle_ccd_toi(
    p0: [f32; 3],
    p1: [f32; 3],
    a0: [f32; 3],
    a1: [f32; 3],
    b0: [f32; 3],
    b1: [f32; 3],
    c0: [f32; 3],
    c1: [f32; 3],
    r_sep: f32,
) -> Option<(f64, Vec3d, Vec3d)> {
    let lerp3 = |u: [f32; 3], v: [f32; 3], t: f32| -> [f32; 3] {
        [
            u[0] + (v[0] - u[0]) * t,
            u[1] + (v[1] - u[1]) * t,
            u[2] + (v[2] - u[2]) * t,
        ]
    };

    let coplanar_val = |t: f64| -> f64 {
        let tf = t as f32;
        let pt = v3_from_f32(lerp3(p0, p1, tf));
        let at = v3_from_f32(lerp3(a0, a1, tf));
        let bt = v3_from_f32(lerp3(b0, b1, tf));
        let ct = v3_from_f32(lerp3(c0, c1, tf));
        dot3d(sub3d(pt, at), cross3d(sub3d(bt, at), sub3d(ct, at)))
    };

    let check_time = |t: f32| -> Option<(f64, Vec3d, Vec3d)> {
        let pt = lerp3(p0, p1, t);
        let at = lerp3(a0, a1, t);
        let bt = lerp3(b0, b1, t);
        let ct = lerp3(c0, c1, t);
        let (cp, _, n) = closest_point_on_triangle(pt, at, bt, ct);
        let diff = sub(pt, cp);
        let dist = norm(diff);
        if dist <= r_sep {
            let out_n = if dist > 1e-7 {
                scale(diff, 1.0 / dist)
            } else {
                n
            };
            return Some((t as f64, v3_from_f32(cp), v3_from_f32(out_n)));
        }
        None
    };

    // Sample 8 segments to bracket all real roots of the cubic coplanarity function in [0, 1]
    let mut prev_t = 0.0_f64;
    let mut prev_f = coplanar_val(0.0);
    if let Some(hit) = check_time(0.0) {
        return Some(hit);
    }
    for k in 1..=8 {
        let cur_t = (k as f64) / 8.0;
        let cur_f = coplanar_val(cur_t);
        if prev_f * cur_f <= 0.0 {
            let mut lo = prev_t;
            let mut hi = cur_t;
            let mut f_lo = prev_f;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                let fm = coplanar_val(mid);
                if f_lo * fm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    f_lo = fm;
                }
            }
            let t_root = (0.5 * (lo + hi)) as f32;
            if let Some(hit) = check_time(t_root) {
                return Some(hit);
            }
        }
        if let Some(hit) = check_time(cur_t as f32) {
            return Some(hit);
        }
        prev_t = cur_t;
        prev_f = cur_f;
    }
    None
}

/// Check whether cloth vertex `vi` is filtered out by Gomez-Nogales et al. (2025)
/// stencil-neighbor filtering against cloth triangle `tri = [a, b, c]`.
/// Skips pairs sharing a vertex or within 1-ring adjacency whose rest UV distance `< 1.25 * d_hat`.
#[inline]
pub fn is_stencil_neighbor_filtered(
    vi: usize,
    tri: [u32; 3],
    one_ring: &[Vec<u32>],
    uv: &[[f32; 2]],
    panel_ids: &[u32],
    d_hat_m: f32,
) -> bool {
    let vu = vi as u32;
    if tri[0] == vu || tri[1] == vu || tri[2] == vu {
        return true;
    }
    // Only filter within the same panel or direct 1-ring topological neighbors
    let thresh2 = (1.25 * d_hat_m).powi(2);
    let p_vi = panel_ids.get(vi).copied().unwrap_or(u32::MAX);
    let u_vi = uv.get(vi).copied().unwrap_or([0.0, 0.0]);
    let ring = one_ring.get(vi);

    for &tv in &tri {
        let tvi = tv as usize;
        let is_ring_nbr = ring.is_some_and(|nbrs| nbrs.binary_search(&tv).is_ok());
        if is_ring_nbr {
            if let Some(&u_tv) = uv.get(tvi) {
                let du = u_vi[0] - u_tv[0];
                let dv = u_vi[1] - u_tv[1];
                if p_vi != panel_ids.get(tvi).copied().unwrap_or(u32::MAX) || du * du + dv * dv < thresh2
                {
                    return true;
                }
            } else {
                return true;
            }
        }
    }
    false
}

/// Find the closest body triangle and robustly determine signed distance + outward normal
/// (averaging normals of tied closest triangles at shared edges/corners to avoid false sign flips).
#[allow(clippy::type_complexity)]
pub fn query_closest_body_contact(
    p: [f32; 3],
    hits: &[usize],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
) -> Option<(usize, [f32; 3], [f32; 3], [f32; 3], f64)> {
    let mut best_d2 = f32::INFINITY;
    let mut best_ti = 0usize;
    let mut best_cp = p;
    let mut best_bary = [1.0_f32, 0.0, 0.0];
    let mut best_face_n = [0.0_f32, 1.0, 0.0];

    for &ti in hits {
        let [a, b, c] = body_tris[ti];
        let (cp, bary, fnrm) = closest_point_on_triangle(
            p,
            body_verts[a as usize],
            body_verts[b as usize],
            body_verts[c as usize],
        );
        let d2 = norm2(sub(p, cp));
        if d2 < best_d2 {
            best_d2 = d2;
            best_ti = ti;
            best_cp = cp;
            best_bary = bary;
            best_face_n = fnrm;
        }
    }

    if !best_d2.is_finite() {
        return None;
    }

    // Collect pseudo-normal by averaging outward normals of all triangles sharing the closest point
    let tol2 = best_d2 + 1e-8;
    let mut avg_n = [0.0_f64; 3];
    for &ti in hits {
        let [a, b, c] = body_tris[ti];
        let (cp, _, fnrm) = closest_point_on_triangle(
            p,
            body_verts[a as usize],
            body_verts[b as usize],
            body_verts[c as usize],
        );
        let d2 = norm2(sub(p, cp));
        if d2 <= tol2 {
            avg_n[0] += fnrm[0] as f64;
            avg_n[1] += fnrm[1] as f64;
            avg_n[2] += fnrm[2] as f64;
        }
    }
    let avg_len = norm3d(avg_n);
    let pseudo_n = if avg_len > 1e-10 {
        [
            (avg_n[0] / avg_len) as f32,
            (avg_n[1] / avg_len) as f32,
            (avg_n[2] / avg_len) as f32,
        ]
    } else {
        best_face_n
    };

    let diff = sub(p, best_cp);
    let dist = norm(diff);
    let sgn = dot(diff, pseudo_n);
    let signed_dist = if sgn >= 0.0 {
        dist as f64
    } else {
        -(dist as f64)
    };
    let out_n = if sgn >= 0.0 && dist > 1e-7 {
        scale(diff, 1.0 / dist)
    } else {
        pseudo_n
    };

    Some((best_ti, best_cp, best_bary, out_n, signed_dist))
}

/// Detect active body & self contacts for the current substep and populate `ContactV3State`.
/// In `BarrierFreeCcd` mode, also performs conservative point-triangle CCD clamping so vertices
/// never tunnel through rigid body triangles or cloth self-layers.
#[allow(clippy::too_many_arguments)]
pub fn detect_contacts_v3(
    pos: &mut [[f32; 3]],
    prev_pos: &[[f32; 3]],
    inv_mass: &[f32],
    vertex_deactivated: &[bool],
    coll_radius: &[f32],
    uv: &[[f32; 2]],
    panel_ids: &[u32],
    layers: &[i32],
    cloth_tris: &[[u32; 3]],
    one_ring: &[Vec<u32>],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    body_bvh: &MortonLbvh,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
    state: &mut ContactV3State,
) {
    let n_v = pos.len();
    let is_deact = |vi: usize| -> bool { vertex_deactivated.get(vi).copied().unwrap_or(false) };
    let d_hat = (cfg.barrier_dhat_mm * 1e-3).max(5e-4);
    let eta = (cfg.barrier_eta_mm * 1e-3).clamp(0.0, d_hat * 0.9);
    let sigma = (cfg.long_range_sigma_mm * 1e-3).max(d_hat * 1.5);
    let max_hits = params.max_contacts_per_vert.max(1) as usize;
    let beta_init = cfg.avbd_beta_init as f64;

    let query_dist = match cfg.contact_mode {
        ContactBarrierMode::LongRangeSmoothDiff => sigma,
        ContactBarrierMode::BarrierFilteredThickness => d_hat * 1.25,
        ContactBarrierMode::BarrierFreeCcd | ContactBarrierMode::LayerShockLegacy => {
            d_hat.max(2e-3) * 1.5
        }
    };

    let mut new_contacts: Vec<ActiveContact> = Vec::new();
    let mut total_overflow = 0u32;
    let mut self_pens = 0u32;

    // 1. Body-cloth contact detection (+ conservative CCD clamp for BarrierFreeCcd / BarrierFilteredThickness)
    if params.enable_body_collision != 0 && !body_tris.is_empty() {
        let dual_cache = &state.dual_cache;
        let body_results: Vec<(Option<[f32; 3]>, Option<ActiveContact>, u32)> = (0..n_v)
            .into_par_iter()
            .map(|i| {
                if inv_mass[i] <= 0.0 || is_deact(i) {
                    return (None, None, 0u32);
                }
                let p_prev = prev_pos[i];
                let mut p_cur = pos[i];
                let r_v = coll_radius[i].max(eta).max(4e-4);
                let pad = query_dist.max(r_v) + 0.005;
                let q = Aabb::swept_segment(p_prev, p_cur, pad);
                let mut hits = Vec::with_capacity(max_hits.min(64));
                let ovf = body_bvh.query_aabb(&q, max_hits, &mut hits);
                if hits.is_empty() {
                    return (None, None, ovf);
                }

                let mut clamped_pos: Option<[f32; 3]> = None;

                // Conservative CCD check against swept body triangles
                if matches!(
                    cfg.contact_mode,
                    ContactBarrierMode::BarrierFreeCcd | ContactBarrierMode::BarrierFilteredThickness
                ) && norm2(sub(p_cur, p_prev)) > (r_v * 0.25).powi(2)
                {
                    let mut best_toi = f64::INFINITY;
                    let mut best_cp = [0.0_f64; 3];
                    let mut best_n = [0.0_f64, 1.0, 0.0];
                    let ccd_r = if cfg.contact_mode == ContactBarrierMode::BarrierFilteredThickness {
                        eta.max(r_v * 0.5)
                    } else {
                        r_v
                    };
                    for &ti in &hits {
                        let [a, b, c] = body_tris[ti];
                        if let Some((toi, cp, n)) = point_static_triangle_ccd_toi(
                            p_prev,
                            p_cur,
                            body_verts[a as usize],
                            body_verts[b as usize],
                            body_verts[c as usize],
                            ccd_r,
                        ) && toi < best_toi
                        {
                            best_toi = toi;
                            best_cp = cp;
                            best_n = n;
                        }
                    }
                    if best_toi < 1.0 {
                        // Conservative backtrack to 0.85 * TOI (and project outside surface if toi == 0)
                        let safe_t = (0.85 * best_toi) as f32;
                        let mut p_safe = add(scale(p_prev, 1.0 - safe_t), scale(p_cur, safe_t));
                        let diff = sub3d(v3_from_f32(p_safe), best_cp);
                        let sd = dot3d(diff, best_n);
                        if sd < ccd_r as f64 {
                            let push = (ccd_r as f64 - sd) as f32;
                            p_safe = add(p_safe, scale([best_n[0] as f32, best_n[1] as f32, best_n[2] as f32], push));
                        }
                        p_cur = p_safe;
                        clamped_pos = Some(p_safe);
                    }
                }

                let Some((best_ti, best_cp, best_bary, out_n, signed_dist)) =
                    query_closest_body_contact(p_cur, &hits, body_verts, body_tris)
                else {
                    return (clamped_pos, None, ovf);
                };

                let activate_dist = match cfg.contact_mode {
                    ContactBarrierMode::LongRangeSmoothDiff => sigma as f64,
                    ContactBarrierMode::BarrierFilteredThickness => d_hat as f64,
                    ContactBarrierMode::BarrierFreeCcd | ContactBarrierMode::LayerShockLegacy => {
                        (r_v + 0.5 * d_hat) as f64
                    }
                };

                if signed_dist < activate_dist {
                    let key = (i as u32, false, best_ti as u32);
                    let (lam, beta) = dual_cache
                        .get(&key)
                        .copied()
                        .unwrap_or((0.0, beta_init));
                    let contact = ActiveContact {
                        cloth_v: i,
                        target_id: best_ti as u32,
                        is_self: false,
                        tri_verts: body_tris[best_ti],
                        bary: best_bary,
                        closest_pt: v3_from_f32(best_cp),
                        normal: v3_from_f32(out_n),
                        signed_dist,
                        min_sep: r_v as f64,
                        lambda_n: lam,
                        beta,
                    };
                    (clamped_pos, Some(contact), ovf)
                } else {
                    (clamped_pos, None, ovf)
                }
            })
            .collect();

        for (i, (maybe_p, maybe_c, ovf)) in body_results.into_iter().enumerate() {
            if let Some(p_new) = maybe_p {
                pos[i] = p_new;
            }
            if let Some(c) = maybe_c {
                new_contacts.push(c);
            }
            total_overflow += ovf;
        }
    }

    // 2. Cloth-cloth self-contact detection with stencil-neighbor filtering
    //    Note: Frozen triangles (`inv_mass == 0 && !deactivated`) stay active obstacles,
    //    while Deactivated triangles (`deactivated == true`) are completely skipped!
    if params.enable_self_collision != 0 && !cloth_tris.is_empty() {
        let tri_aabbs: Vec<Aabb> = cloth_tris
            .par_iter()
            .map(|&[a, b, c]| {
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                let pad = query_dist
                    .max(coll_radius[ia].max(coll_radius[ib]).max(coll_radius[ic]));
                Aabb::from_points(
                    &[
                        pos[ia],
                        pos[ib],
                        pos[ic],
                        prev_pos[ia],
                        prev_pos[ib],
                        prev_pos[ic],
                    ],
                    pad,
                )
            })
            .collect();
        let self_bvh = MortonLbvh::build(&tri_aabbs);
        let dual_cache = &state.dual_cache;

        type SelfContactStep = (Option<[f32; 3]>, Option<ActiveContact>, u32, u32);
        let self_results: Vec<SelfContactStep> = (0..n_v)
            .into_par_iter()
            .map(|i| {
                if inv_mass[i] <= 0.0 || is_deact(i) {
                    return (None, None, 0u32, 0u32);
                }
                let mut p_cur = pos[i];
                let p_prev = prev_pos[i];
                let r_i = coll_radius[i].max(eta * 0.5).max(3e-4);
                let q = Aabb::swept_segment(p_prev, p_cur, query_dist.max(r_i));
                let mut hits = Vec::with_capacity(max_hits.min(32));
                let ovf = self_bvh.query_aabb_filtered(&q, max_hits, &mut hits, |ti| {
                    let tri = cloth_tris[ti];
                    if is_deact(tri[0] as usize)
                        || is_deact(tri[1] as usize)
                        || is_deact(tri[2] as usize)
                    {
                        return false;
                    }
                    !is_stencil_neighbor_filtered(i, tri, one_ring, uv, panel_ids, d_hat)
                });
                if hits.is_empty() {
                    return (None, None, ovf, 0u32);
                }

                let mut clamped_pos: Option<[f32; 3]> = None;
                let mut best_d = f64::INFINITY;
                let mut best_contact: Option<ActiveContact> = None;
                let mut pen_flag = 0u32;

                for &ti in &hits {
                    let tri = cloth_tris[ti];
                    let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    let r_tri = (coll_radius[ia] + coll_radius[ib] + coll_radius[ic]) / 3.0;
                    let min_sep = (r_i + r_tri).max(eta);
                    let tri_frozen =
                        inv_mass[ia] <= 0.0 && inv_mass[ib] <= 0.0 && inv_mass[ic] <= 0.0;

                    if (cfg.contact_mode == ContactBarrierMode::BarrierFreeCcd || tri_frozen)
                        && let Some((toi, cp_ccd, n_ccd)) = point_moving_triangle_ccd_toi(
                            p_prev,
                            p_cur,
                            prev_pos[ia],
                            pos[ia],
                            prev_pos[ib],
                            pos[ib],
                            prev_pos[ic],
                            pos[ic],
                            min_sep,
                        )
                    {
                        // For frozen cloth obstacles, backtrack to 0.85 * TOI & push outside
                        // the approach side so fast falling cloth never tunnels through frozen panels.
                        if tri_frozen {
                            let safe_t = (0.85 * toi) as f32;
                            let mut p_safe = add(scale(p_prev, 1.0 - safe_t), scale(p_cur, safe_t));
                            let approach = sub(p_prev, [cp_ccd[0] as f32, cp_ccd[1] as f32, cp_ccd[2] as f32]);
                            let mut out_n = n_ccd;
                            if dot3d(v3_from_f32(approach), out_n) < 0.0 {
                                out_n = scale3d(out_n, -1.0);
                            }
                            let sd = dot3d(sub3d(v3_from_f32(p_safe), cp_ccd), out_n);
                            if sd < min_sep as f64 {
                                let push = (min_sep as f64 - sd) as f32;
                                p_safe = add(
                                    p_safe,
                                    scale([out_n[0] as f32, out_n[1] as f32, out_n[2] as f32], push),
                                );
                            }
                            p_cur = p_safe;
                            clamped_pos = Some(p_safe);
                            let (_, bary, _) =
                                closest_point_on_triangle(p_cur, pos[ia], pos[ib], pos[ic]);
                            let sd_now = dot3d(sub3d(v3_from_f32(p_cur), cp_ccd), out_n);
                            if sd_now < best_d {
                                best_d = sd_now;
                                let key = (i as u32, true, ti as u32);
                                let (lam, beta) =
                                    dual_cache.get(&key).copied().unwrap_or((0.0, beta_init));
                                best_contact = Some(ActiveContact {
                                    cloth_v: i,
                                    target_id: ti as u32,
                                    is_self: true,
                                    tri_verts: tri,
                                    bary,
                                    closest_pt: cp_ccd,
                                    normal: out_n,
                                    signed_dist: sd_now,
                                    min_sep: min_sep as f64,
                                    lambda_n: lam,
                                    beta,
                                });
                            }
                            continue;
                        }

                        let (cp_now, bary, tri_n) =
                            closest_point_on_triangle(p_cur, pos[ia], pos[ib], pos[ic]);
                        let diff = sub(p_cur, cp_now);
                        let dist = norm(diff) as f64;
                        let mut out_n = if dist > 1e-7 {
                            scale3d(v3_from_f32(diff), 1.0 / dist)
                        } else {
                            n_ccd
                        };
                        if layers[i] > layers[ia] && dot3d(out_n, v3_from_f32(tri_n)) < 0.0 {
                            out_n = v3_from_f32(tri_n);
                            pen_flag = 1;
                        }
                        if dist < best_d {
                            best_d = dist;
                            let key = (i as u32, true, ti as u32);
                            let (lam, beta) =
                                dual_cache.get(&key).copied().unwrap_or((0.0, beta_init));
                            best_contact = Some(ActiveContact {
                                cloth_v: i,
                                target_id: ti as u32,
                                is_self: true,
                                tri_verts: tri,
                                bary,
                                closest_pt: cp_ccd,
                                normal: out_n,
                                signed_dist: dist,
                                min_sep: min_sep as f64,
                                lambda_n: lam,
                                beta,
                            });
                        }
                        continue;
                    }

                    let (cp, bary, tri_n) =
                        closest_point_on_triangle(p_cur, pos[ia], pos[ib], pos[ic]);
                    let diff = sub(p_cur, cp);
                    let dist = norm(diff) as f64;
                    let act = if tri_frozen {
                        (min_sep * 4.0 + 0.008).max(d_hat) as f64
                    } else {
                        match cfg.contact_mode {
                            ContactBarrierMode::LongRangeSmoothDiff => sigma as f64,
                            ContactBarrierMode::BarrierFilteredThickness => d_hat as f64,
                            _ => (min_sep + 0.5 * d_hat) as f64,
                        }
                    };
                    if dist < act && dist < best_d {
                        let mut out_n = if dist > 1e-7 {
                            scale3d(v3_from_f32(diff), 1.0 / dist)
                        } else {
                            v3_from_f32(tri_n)
                        };
                        let mut sd = dist;
                        if tri_frozen {
                            let prev_side = dot(sub(p_prev, cp), tri_n);
                            let obs_n = if prev_side < -1e-9 {
                                scale(tri_n, -1.0)
                            } else if prev_side > 1e-9 {
                                tri_n
                            } else if dot(diff, tri_n) < 0.0 {
                                scale(tri_n, -1.0)
                            } else {
                                tri_n
                            };
                            let s_obs = dot(diff, obs_n) as f64;
                            out_n = v3_from_f32(obs_n);
                            sd = s_obs;
                            if s_obs < min_sep as f64 {
                                if s_obs < 0.0 {
                                    pen_flag = 1;
                                }
                                let push = (min_sep as f64 - s_obs) as f32;
                                p_cur = add(p_cur, scale(obs_n, push));
                                clamped_pos = Some(p_cur);
                                sd = min_sep as f64;
                            }
                        } else if layers[i] > layers[ia] {
                            let s_layer = dot(diff, tri_n);
                            if s_layer < 0.0 {
                                pen_flag = 1;
                                sd = s_layer as f64;
                                out_n = v3_from_f32(tri_n);
                            }
                        }
                        if sd < best_d {
                            best_d = sd;
                            let key = (i as u32, true, ti as u32);
                            let (lam, beta) =
                                dual_cache.get(&key).copied().unwrap_or((0.0, beta_init));
                            best_contact = Some(ActiveContact {
                                cloth_v: i,
                                target_id: ti as u32,
                                is_self: true,
                                tri_verts: tri,
                                bary,
                                closest_pt: v3_from_f32(cp),
                                normal: out_n,
                                signed_dist: sd,
                                min_sep: min_sep as f64,
                                lambda_n: lam,
                                beta,
                            });
                        }
                    }
                }
                (clamped_pos, best_contact, ovf, pen_flag)
            })
            .collect();

        for (i, (maybe_p, maybe_c, ovf, pen)) in self_results.into_iter().enumerate() {
            if let Some(p_new) = maybe_p {
                pos[i] = p_new;
            }
            if let Some(c) = maybe_c {
                new_contacts.push(c);
            }
            total_overflow += ovf;
            self_pens += pen;
        }
    }

    state.active_contacts = new_contacts;
    state.overflow_count = total_overflow;
    state.self_penetrations = self_pens;
    state.rebuild_csr(n_v);
}

/// Evaluate contact energy, gradient, and PSD 3x3 Hessian contribution for a single `ActiveContact`
/// at vertex position `x_i` (with substep start position `x_prev_i`) under the configured
/// `ContactBarrierMode`, including lagged IPC Coulomb friction.
#[allow(clippy::too_many_arguments)]
pub fn eval_contact_vertex_term(
    c: &ActiveContact,
    x_i: Vec3d,
    x_prev_i: Vec3d,
    m_i: f64,
    h: f64,
    mu: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
    include_friction: bool,
) -> (f64, Vec3d, Mat3d) {
    let n = c.normal;
    // Current signed distance along contact normal
    let d = dot3d(sub3d(x_i, c.closest_pt), n);
    let d_hat = (cfg.barrier_dhat_mm * 1e-3).max(5e-4) as f64;
    let eta = (cfg.barrier_eta_mm * 1e-3).clamp(0.0, (d_hat as f32) * 0.9) as f64;
    let sigma = (cfg.long_range_sigma_mm * 1e-3).max((d_hat as f32) * 1.5) as f64;
    let c_stiff = params.contact_stiffness.clamp(0.05, 10.0) as f64;
    let inv_h2 = 1.0 / (h * h).max(1e-12);
    let k_scale = (m_i * inv_h2).max(200.0) * c_stiff;

    let (e_n, g_n, h_n, f_n_lagged) = match cfg.contact_mode {
        ContactBarrierMode::BarrierFilteredThickness => {
            let (b, bp, bpp) = eval_biphasic_ipc_barrier(d, d_hat, eta);
            let kappa = k_scale * 2.0;
            let f_norm = (-kappa * bp).max(0.0);
            (
                kappa * b,
                scale3d(n, kappa * bp),
                mat3_outer(n, n, kappa * bpp),
                if c.lambda_n > 0.0 { c.lambda_n } else { f_norm },
            )
        }
        ContactBarrierMode::BarrierFreeCcd | ContactBarrierMode::LayerShockLegacy => {
            let violation = c.min_sep - d; // > 0 when penetrating
            let f_eff = c.lambda_n + c.beta * violation;
            if f_eff > 0.0 {
                // E_AL = lambda * C + 0.5 * beta * C^2, dC/dx = -n
                let e = c.lambda_n * violation + 0.5 * c.beta * violation * violation;
                let g = scale3d(n, -f_eff);
                let h_mat = mat3_outer(n, n, c.beta);
                // Lagged normal force for Coulomb friction: use converged dual lambda_n when
                // available, or inertial-scaled contact impulse on first contact iteration.
                let f_lag = if c.lambda_n > 1e-12 {
                    c.lambda_n
                } else {
                    (k_scale * violation.max(0.0)).min(f_eff)
                };
                (e.max(0.0), g, h_mat, f_lag)
            } else {
                (0.0, [0.0; 3], mat3_zero(), 0.0)
            }
        }
        ContactBarrierMode::LongRangeSmoothDiff => {
            let k_core = k_scale * 4.0;
            let k_long = (k_scale * 0.02).max(1.0);
            let (phi, dphi, ddphi) =
                eval_long_range_smooth_contact(d, d_hat, sigma, k_core, k_long);
            let f_norm = (-dphi).max(0.0);
            (
                phi,
                scale3d(n, dphi),
                mat3_outer(n, n, ddphi),
                if c.lambda_n > 0.0 { c.lambda_n } else { f_norm },
            )
        }
    };

    if include_friction && f_n_lagged > 1e-12 && mu > 1e-8 {
        let u_rel = sub3d(x_i, x_prev_i);
        let eps_u = (1e-3 * h).max(1e-6);
        let (e_f, g_f, h_f) = eval_lagged_ipc_friction(u_rel, n, f_n_lagged, mu, eps_u);
        (e_n + e_f, add3d(g_n, g_f), mat3_add(h_n, h_f))
    } else {
        (e_n, g_n, h_n)
    }
}

/// Update persistent AVBD contact inequality dual multipliers (`lambda_c >= 0`) and penalties
/// after each AVBD sweep, caching normal forces for lagged IPC Coulomb friction.
pub fn update_contact_duals_v3(
    pos: &[[f32; 3]],
    inv_mass: &[f32],
    h: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
    state: &mut ContactV3State,
) {
    let d_hat = (cfg.barrier_dhat_mm * 1e-3).max(5e-4) as f64;
    let eta = (cfg.barrier_eta_mm * 1e-3).clamp(0.0, (d_hat as f32) * 0.9) as f64;
    let sigma = (cfg.long_range_sigma_mm * 1e-3).max((d_hat as f32) * 1.5) as f64;
    let beta_max = cfg.avbd_beta_max as f64;
    let c_stiff = params.contact_stiffness.clamp(0.05, 10.0) as f64;
    let inv_h2 = 1.0 / (h * h).max(1e-12);

    for c in &mut state.active_contacts {
        let xi = v3_from_f32(pos[c.cloth_v]);
        let d = dot3d(sub3d(xi, c.closest_pt), c.normal);
        c.signed_dist = d;
        let w = inv_mass[c.cloth_v] as f64;
        let m_i = if w > 0.0 { 1.0 / w } else { 1.0 };
        let k_scale = (m_i * inv_h2).max(200.0) * c_stiff;

        match cfg.contact_mode {
            ContactBarrierMode::BarrierFreeCcd | ContactBarrierMode::LayerShockLegacy => {
                let violation = c.min_sep - d;
                c.lambda_n = (c.lambda_n + c.beta * violation).max(0.0);
                if violation > 1e-5 {
                    c.beta = (c.beta * 1.5).min(beta_max);
                }
            }
            ContactBarrierMode::BarrierFilteredThickness => {
                let (_, bp, _) = eval_biphasic_ipc_barrier(d, d_hat, eta);
                c.lambda_n = (-(k_scale * 2.0) * bp).max(0.0);
            }
            ContactBarrierMode::LongRangeSmoothDiff => {
                let k_core = k_scale * 4.0;
                let k_long = (k_scale * 0.02).max(1.0);
                let (_, dphi, _) = eval_long_range_smooth_contact(d, d_hat, sigma, k_core, k_long);
                c.lambda_n = (-dphi).max(0.0);
            }
        }

        let key = (c.cloth_v as u32, c.is_self, c.target_id);
        state.dual_cache.insert(key, (c.lambda_n, c.beta));
    }
}

/// Post-sweep conservative BVH body CCD + minimum-clearance safety projection so vertices
/// that enter the body contact zone mid-sweep never penetrate the rigid collider.
#[allow(clippy::too_many_arguments)]
pub fn enforce_post_sweep_ccd_body_safety(
    pos: &mut [[f32; 3]],
    prev_pos: &[[f32; 3]],
    inv_mass: &[f32],
    coll_radius: &[f32],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    body_bvh: &MortonLbvh,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
) {
    if params.enable_body_collision == 0 || body_tris.is_empty() {
        return;
    }
    let max_hits = params.max_contacts_per_vert.max(1) as usize;
    let eta = (cfg.barrier_eta_mm * 1e-3).max(1e-4);

    let corrections: Vec<Option<[f32; 3]>> = (0..pos.len())
        .into_par_iter()
        .map(|i| {
            if inv_mass[i] <= 0.0 {
                return None;
            }
            let p_prev = prev_pos[i];
            let mut p_cur = pos[i];
            let floor_r = if cfg.contact_mode == ContactBarrierMode::BarrierFreeCcd {
                coll_radius[i].max(eta).max(4e-4)
            } else {
                eta
            };
            let q = Aabb::swept_segment(p_prev, p_cur, floor_r + 0.01);
            let mut hits = Vec::with_capacity(max_hits.min(32));
            let _ = body_bvh.query_aabb(&q, max_hits, &mut hits);
            if hits.is_empty() {
                return None;
            }

            let mut changed = false;
            // 1. Conservative CCD check along swept segment [p_prev -> p_cur]
            if cfg.contact_mode == ContactBarrierMode::BarrierFreeCcd
                && norm2(sub(p_cur, p_prev)) > (floor_r * 0.25).powi(2)
            {
                let mut best_toi = f64::INFINITY;
                for &ti in &hits {
                    let [a, b, c] = body_tris[ti];
                    if let Some((toi, _, _)) = point_static_triangle_ccd_toi(
                        p_prev,
                        p_cur,
                        body_verts[a as usize],
                        body_verts[b as usize],
                        body_verts[c as usize],
                        floor_r,
                    ) && toi < best_toi
                    {
                        best_toi = toi;
                    }
                }
                if best_toi > 0.0 && best_toi < 1.0 {
                    let safe_t = (0.9 * best_toi) as f32;
                    p_cur = add(scale(p_prev, 1.0 - safe_t), scale(p_cur, safe_t));
                    changed = true;
                }
            }

            // 2. Final outward normal clearance check
            if let Some((_, _, _, out_n, signed_dist)) =
                query_closest_body_contact(p_cur, &hits, body_verts, body_tris)
                && signed_dist < floor_r as f64
            {
                let push = (floor_r as f64 - signed_dist) as f32;
                p_cur = add(p_cur, scale(out_n, push));
                changed = true;
            }

            if changed { Some(p_cur) } else { None }
        })
        .collect();

    for (i, corr) in corrections.into_iter().enumerate() {
        if let Some(p_new) = corr {
            pos[i] = p_new;
        }
    }
}

/// Measure final body penetration diagnostics `(max_penetration_mm, penetrating_verts)`
/// over all cloth vertices against the rigid body collider.
pub fn measure_body_penetration(
    pos: &[[f32; 3]],
    inv_mass: &[f32],
    coll_radius: &[f32],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    body_bvh: &MortonLbvh,
    params: &SolverParamsPod,
) -> (f32, u32) {
    if params.enable_body_collision == 0 || body_tris.is_empty() {
        return (0.0, 0);
    }
    let max_hits = params.max_contacts_per_vert.max(1) as usize;
    let (max_pen_m, pen_cnt) = pos
        .par_iter()
        .enumerate()
        .map(|(i, &p)| {
            if inv_mass[i] <= 0.0 {
                return (0.0_f32, 0u32);
            }
            let r = coll_radius[i].max(5e-4) + 0.02;
            let q = Aabb::from_points(&[p], r);
            let mut hits = Vec::with_capacity(max_hits.min(32));
            let _ = body_bvh.query_aabb(&q, max_hits, &mut hits);
            if hits.is_empty() {
                return (0.0_f32, 0u32);
            }
            if let Some((_, _, _, _, signed_dist)) =
                query_closest_body_contact(p, &hits, body_verts, body_tris)
                && signed_dist < -1e-6
            {
                return ((-signed_dist) as f32, 1u32);
            }
            (0.0_f32, 0u32)
        })
        .reduce(|| (0.0_f32, 0u32), |(m1, c1), (m2, c2)| (m1.max(m2), c1 + c2));
    (max_pen_m * 1000.0, pen_cnt)
}
