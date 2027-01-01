//! 2026–2027 `AvbdSchurPaa` Cloth Solver Core:
//! - Greedy parallel vertex graph coloring over triangles, bends, seams, buttons, and attachments.
//! - Exact orthotropic StVK membrane energy, gradient, and 3x3 diagonal/off-diagonal Hessians.
//! - StiffGIPC `C^2`-continuous clamped cubic inexact `I_5` strain-limiting potential.
//! - Discrete dihedral bending with buckling dropoff and simplified local Rayleigh damping.
//! - Augmented Vertex Block Descent (AVBD) hard constraints with per-constraint dual multipliers
//!   and adaptive penalties (`beta in [beta_0, beta_max]`, warm-start decay `gamma`).
//! - Local Schur Relaxation (`SchurVBD`) mitigating VBD pseudo-stiffness on stiff woven fabrics.
//! - Chebyshev-accelerated color sweeps with energy-safeguarded Periodic Anderson Acceleration (`PAA-VBD`).

use crate::CompiledPinTack;
use crate::contact_v3::{
    ContactV3State, detect_contacts_v3, enforce_post_sweep_ccd_body_safety,
    eval_contact_vertex_term, measure_body_penetration, update_contact_duals_v3,
};
use crate::kernels_cpu::{
    apply_pressure_and_volume_constraints, apply_solidify_angle_retention,
    apply_solidify_shape_retention, signed_dihedral_angle,
};
use crate::lbvh::{MortonLbvh, closest_point_on_triangle};
use crate::math::{
    Mat3d, Vec3d, add3d, cross3d, dot3d, inv_sym_3x3_f64, mat3_add, mat3_diag, mat3_mul,
    mat3_outer, mat3_scale, mat3_sub, mat3_sym, mat3_transpose, mat3_zero, norm, norm2_3d, norm3d,
    project_sym_3x3_spd, scale3d, solve_sym_3x3_f64, sub, sub3d, sym_3x3_eigen, v3_from_f32,
    v3_to_f32,
};
use garment_ir::{
    AttachConstraintPod, BendConstraintPod, ButtonConstraintPod, DiagnosticsPod, PressureZoneSpec,
    SeamConstraintPod, SolverConfigV3, SolverParamsPod, StrainLimitModel, TriCraftPod,
    TriStvkConstraintPod,
};
use rayon::prelude::*;
use std::time::Instant;

/// Disjoint-index wrapper for conflict-free vertex-colored Rayon sweeps.
/// Safety invariant: greedy vertex coloring guarantees no two vertices in the same color class
/// share a triangle, bend, seam, or button constraint, so concurrent writes to `pos[i]` for `i`
/// in color `c` never race with reads of neighbor positions `pos[j]` (`j` is in a different color).
#[derive(Clone, Copy)]
struct SyncPosPtr {
    ptr: *mut [f32; 3],
    len: usize,
}
unsafe impl Send for SyncPosPtr {}
unsafe impl Sync for SyncPosPtr {}

impl SyncPosPtr {
    #[inline]
    fn from_slice(s: &mut [[f32; 3]]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
        }
    }

    #[inline]
    unsafe fn write(&self, idx: usize, val: [f32; 3]) {
        debug_assert!(idx < self.len);
        unsafe {
            *self.ptr.add(idx) = val;
        }
    }
}

/// Vertex-colored conflict-free execution graph + per-vertex incident constraint lists.
#[derive(Debug, Clone, Default)]
pub struct VertexColoring {
    pub colors: Vec<Vec<u32>>,
    pub vertex_color: Vec<u32>,
    /// Triangle-only 1-ring sorted neighbors (used for stencil-neighbor contact filtering).
    pub tri_one_ring: Vec<Vec<u32>>,
    /// Incident triangle constraints: `(tri_idx, local_slot in 0..3)`.
    pub inc_tris: Vec<Vec<(usize, u8)>>,
    /// Incident bend constraints: `(bend_idx, local_slot in 0..4)`.
    pub inc_bends: Vec<Vec<(usize, u8)>>,
    /// Incident seam constraints: `(seam_idx, is_vertex_a)`.
    pub inc_seams: Vec<Vec<(usize, bool)>>,
    /// Incident button constraints: `(button_idx, is_v_button)`.
    pub inc_buttons: Vec<Vec<(usize, bool)>>,
    /// Incident body attachment constraints: `attach_idx`.
    pub inc_attaches: Vec<Vec<usize>>,
}

/// Build greedy vertex coloring and vertex-incident constraint adjacency over all cloth constraints.
pub fn build_vertex_coloring(
    n_verts: usize,
    tris: &[TriStvkConstraintPod],
    bends: &[BendConstraintPod],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &[AttachConstraintPod],
) -> VertexColoring {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut tri_one_ring: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut inc_tris: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_verts];
    let mut inc_bends: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_verts];
    let mut inc_seams: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n_verts];
    let mut inc_buttons: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n_verts];
    let mut inc_attaches: Vec<Vec<usize>> = vec![Vec::new(); n_verts];

    let add_edge = |a: u32, b: u32, list: &mut [Vec<u32>]| {
        let (ia, ib) = (a as usize, b as usize);
        if ia < n_verts && ib < n_verts && ia != ib {
            list[ia].push(b);
            list[ib].push(a);
        }
    };

    for (ti, tc) in tris.iter().enumerate() {
        let [v0, v1, v2] = tc.v;
        if v0 == v1 || v1 == v2 || v2 == v0 {
            continue;
        }
        if (v0 as usize) < n_verts && (v1 as usize) < n_verts && (v2 as usize) < n_verts {
            inc_tris[v0 as usize].push((ti, 0));
            inc_tris[v1 as usize].push((ti, 1));
            inc_tris[v2 as usize].push((ti, 2));
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                add_edge(a, b, &mut adj);
                add_edge(a, b, &mut tri_one_ring);
            }
        }
    }

    for (bi, bc) in bends.iter().enumerate() {
        let [v0, v1, v2, v3] = bc.v;
        if v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3 {
            continue;
        }
        if (v0 as usize) < n_verts
            && (v1 as usize) < n_verts
            && (v2 as usize) < n_verts
            && (v3 as usize) < n_verts
        {
            inc_bends[v0 as usize].push((bi, 0));
            inc_bends[v1 as usize].push((bi, 1));
            inc_bends[v2 as usize].push((bi, 2));
            inc_bends[v3 as usize].push((bi, 3));
            for (a, b) in [(v0, v1), (v0, v2), (v0, v3), (v1, v2), (v1, v3), (v2, v3)] {
                add_edge(a, b, &mut adj);
            }
        }
    }

    for (si, sc) in seams.iter().enumerate() {
        let (va, vb) = (sc.v_a, sc.v_b);
        if va != vb && (va as usize) < n_verts && (vb as usize) < n_verts {
            inc_seams[va as usize].push((si, true));
            inc_seams[vb as usize].push((si, false));
            add_edge(va, vb, &mut adj);
        }
    }

    for (bi, btn) in buttons.iter().enumerate() {
        let (va, vb) = (btn.v_button, btn.v_hole);
        if va != vb && (va as usize) < n_verts && (vb as usize) < n_verts {
            inc_buttons[va as usize].push((bi, true));
            inc_buttons[vb as usize].push((bi, false));
            add_edge(va, vb, &mut adj);
        }
    }

    for (ai, ac) in attaches.iter().enumerate() {
        let vi = ac.cloth_v as usize;
        if vi < n_verts {
            inc_attaches[vi].push(ai);
        }
    }

    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    for list in &mut tri_one_ring {
        list.sort_unstable();
        list.dedup();
    }

    // Welsh-Powell descending-degree greedy vertex coloring
    let mut order: Vec<usize> = (0..n_verts).collect();
    order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut vertex_color = vec![u32::MAX; n_verts];
    let mut used_stamp = Vec::<u32>::new();
    let mut num_colors = 0usize;

    for (step_idx, &v) in order.iter().enumerate() {
        let stamp = (step_idx + 1) as u32;
        for &nbr in &adj[v] {
            let c = vertex_color[nbr as usize];
            if c != u32::MAX {
                let cu = c as usize;
                if cu >= used_stamp.len() {
                    used_stamp.resize(cu + 1, 0);
                }
                used_stamp[cu] = stamp;
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        vertex_color[v] = chosen as u32;
        num_colors = num_colors.max(chosen + 1);
    }

    let mut colors: Vec<Vec<u32>> = vec![Vec::new(); num_colors];
    for (v, &c) in vertex_color.iter().enumerate() {
        colors[c as usize].push(v as u32);
    }

    VertexColoring {
        colors,
        vertex_color,
        tri_one_ring,
        inc_tris,
        inc_bends,
        inc_seams,
        inc_buttons,
        inc_attaches,
    }
}

/// Persistent AVBD state: vertex coloring + per-constraint dual multipliers & adaptive penalties.
#[derive(Debug, Clone, Default)]
pub struct AvbdSolverState {
    pub coloring: VertexColoring,
    /// Dual multipliers & adaptive penalties for seams: `([lx, ly, lz], beta)`.
    pub seam_duals: Vec<(Vec3d, f64)>,
    /// Dual multipliers & adaptive penalties for buttons: `(lambda, beta)`.
    pub button_duals: Vec<(f64, f64)>,
    /// Dual multipliers & adaptive penalties for attachments: `([lx, ly, lz], beta)`.
    pub attach_duals: Vec<(Vec3d, f64)>,
    /// Persistent contact state for `contact_v3`.
    pub contact_state: ContactV3State,
    /// Topology fingerprint `(n_v, n_tri, n_bend, n_seam, n_btn, n_att, welded)` for lazy sync.
    topo_sig: (usize, usize, usize, usize, usize, usize, bool),
}

impl AvbdSolverState {
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_synced(
        &mut self,
        n_verts: usize,
        tris: &[TriStvkConstraintPod],
        bends: &[BendConstraintPod],
        seams: &[SeamConstraintPod],
        buttons: &[ButtonConstraintPod],
        attaches: &[AttachConstraintPod],
        welded: bool,
        beta_init: f64,
    ) {
        let sig = (
            n_verts,
            tris.len(),
            bends.len(),
            seams.len(),
            buttons.len(),
            attaches.len(),
            welded,
        );
        if self.topo_sig != sig {
            self.coloring = build_vertex_coloring(n_verts, tris, bends, seams, buttons, attaches);
            self.seam_duals.clear();
            self.seam_duals.resize(seams.len(), ([0.0; 3], beta_init));
            self.button_duals.clear();
            self.button_duals.resize(buttons.len(), (0.0, beta_init));
            self.attach_duals.clear();
            self.attach_duals.resize(attaches.len(), ([0.0; 3], beta_init));
            self.topo_sig = sig;
        }
    }

    pub fn warm_start_decay(&mut self, gamma: f64, beta_init: f64) {
        for (lam, beta) in &mut self.seam_duals {
            lam[0] *= gamma;
            lam[1] *= gamma;
            lam[2] *= gamma;
            *beta = (*beta * gamma).max(beta_init);
        }
        for (lam, beta) in &mut self.button_duals {
            *lam *= gamma;
            *beta = (*beta * gamma).max(beta_init);
        }
        for (lam, beta) in &mut self.attach_duals {
            lam[0] *= gamma;
            lam[1] *= gamma;
            lam[2] *= gamma;
            *beta = (*beta * gamma).max(beta_init);
        }
        self.contact_state.warm_start_decay(gamma, beta_init);
    }
}

/// Evaluate exact Orthotropic StVK triangle membrane potential, per-vertex gradients,
/// and all 3x3 Hessian blocks `H[alpha][beta] = d^2 Psi / (dx_alpha dx_beta)`.
///
/// When `psd_diag_geo` is true, negative geometric stress terms on diagonal blocks are clamped
/// to keep diagonal blocks strictly PSD during Newton descent; when false, returns the exact
/// analytical Hessian (for implicit-adjoint differentiation).
pub fn eval_tri_stvk_energy_grad_hess(
    c: &TriStvkConstraintPod,
    x0: Vec3d,
    x1: Vec3d,
    x2: Vec3d,
    psd_diag_geo: bool,
) -> (f64, [Vec3d; 3], [[Mat3d; 3]; 3], f32, f32) {
    let a = c.rest_area as f64;
    if a <= 1e-12 {
        return (0.0, [[0.0; 3]; 3], [[mat3_zero(); 3]; 3], 0.0, 0.0);
    }
    let d00 = c.dm_inv[0] as f64;
    let d10 = c.dm_inv[1] as f64;
    let d01 = c.dm_inv[2] as f64;
    let d11 = c.dm_inv[3] as f64;

    let bu = [-(d00 + d10), d00, d10];
    let bv = [-(d01 + d11), d01, d11];

    let e1 = sub3d(x1, x0);
    let e2 = sub3d(x2, x0);
    let f_u = add3d(scale3d(e1, d00), scale3d(e2, d10));
    let f_v = add3d(scale3d(e1, d01), scale3d(e2, d11));

    let e_uu = 0.5 * (dot3d(f_u, f_u) - 1.0);
    let e_vv = 0.5 * (dot3d(f_v, f_v) - 1.0);
    let gamma_uv = dot3d(f_u, f_v);

    let comp = (c.comp_ratio as f64).max(1e-4);
    let ku = if e_uu < 0.0 {
        (c.stretch_warp as f64 * comp).max(1e-3)
    } else {
        (c.stretch_warp as f64).max(1e-3)
    };
    let kv = if e_vv < 0.0 {
        (c.stretch_weft as f64 * comp).max(1e-3)
    } else {
        (c.stretch_weft as f64).max(1e-3)
    };
    let ks = (c.shear as f64).max(1e-3);
    let nu = (c.poisson as f64).clamp(0.0, 0.48);
    let c_nu = 1.0 / (1.0 - nu * nu);
    let k_uv = nu * (ku * kv).sqrt();

    let energy = a
        * (0.5 * c_nu * (ku * e_uu * e_uu + 2.0 * k_uv * e_uu * e_vv + kv * e_vv * e_vv)
            + 0.5 * ks * gamma_uv * gamma_uv);

    let s_uu = c_nu * (ku * e_uu + k_uv * e_vv);
    let s_vv = c_nu * (k_uv * e_uu + kv * e_vv);
    let s_uv = ks * gamma_uv;

    let p_u = add3d(scale3d(f_u, s_uu), scale3d(f_v, s_uv));
    let p_v = add3d(scale3d(f_u, s_uv), scale3d(f_v, s_vv));

    let mut grads = [[0.0; 3]; 3];
    let mut gu = [[0.0; 3]; 3];
    let mut gv = [[0.0; 3]; 3];
    let mut gs = [[0.0; 3]; 3];
    for alpha in 0..3 {
        grads[alpha] = scale3d(add3d(scale3d(p_u, bu[alpha]), scale3d(p_v, bv[alpha])), a);
        gu[alpha] = scale3d(f_u, bu[alpha]);
        gv[alpha] = scale3d(f_v, bv[alpha]);
        gs[alpha] = add3d(scale3d(f_v, bu[alpha]), scale3d(f_u, bv[alpha]));
    }

    let mut hess = [[mat3_zero(); 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut h = mat3_outer(gu[alpha], gu[beta], a * c_nu * ku);
            h = mat3_add(h, mat3_outer(gv[alpha], gv[beta], a * c_nu * kv));
            h = mat3_add(h, mat3_outer(gu[alpha], gv[beta], a * c_nu * k_uv));
            h = mat3_add(h, mat3_outer(gv[alpha], gu[beta], a * c_nu * k_uv));
            h = mat3_add(h, mat3_outer(gs[alpha], gs[beta], a * ks));

            let geo_coeff = a
                * (s_uu * bu[alpha] * bu[beta]
                    + s_vv * bv[alpha] * bv[beta]
                    + s_uv * (bu[alpha] * bv[beta] + bv[alpha] * bu[beta]));
            let geo_eff = if psd_diag_geo && alpha == beta {
                geo_coeff.max(0.0)
            } else {
                geo_coeff
            };
            if geo_eff.abs() > 1e-18 {
                h = mat3_add(h, mat3_diag(geo_eff));
            }
            hess[alpha][beta] = h;
        }
    }

    let su = norm3d(f_u);
    let sv = norm3d(f_v);
    let max_eng_strain = (su - 1.0).abs().max((sv - 1.0).abs()) as f32;
    let vm_kpa = (s_uu * s_uu - s_uu * s_vv + s_vv * s_vv + 3.0 * s_uv * s_uv)
        .max(0.0)
        .sqrt() as f32;

    (energy, grads, hess, max_eng_strain, vm_kpa)
}

/// Evaluate StiffGIPC `C^2`-continuous clamped cubic inexact `I_5` strain-limiting potential:
/// `Psi_SL^u = lambda' * a_t * max(s_u - s_max^u, 0)^3` (and identically for weft `s_v`),
/// returning exact energy, exact per-vertex gradients `g_alpha`, and exact PSD 3x3 Hessian blocks
/// `H[alpha][beta]`.
pub fn eval_tri_i5_energy_grad_hess(
    c: &TriStvkConstraintPod,
    x0: Vec3d,
    x1: Vec3d,
    x2: Vec3d,
    lambda_prime: f64,
) -> (f64, [Vec3d; 3], [[Mat3d; 3]; 3]) {
    let a = c.rest_area as f64;
    if a <= 1e-12 || lambda_prime <= 0.0 {
        return (0.0, [[0.0; 3]; 3], [[mat3_zero(); 3]; 3]);
    }
    let d00 = c.dm_inv[0] as f64;
    let d10 = c.dm_inv[1] as f64;
    let d01 = c.dm_inv[2] as f64;
    let d11 = c.dm_inv[3] as f64;

    let bu = [-(d00 + d10), d00, d10];
    let bv = [-(d01 + d11), d01, d11];

    let e1 = sub3d(x1, x0);
    let e2 = sub3d(x2, x0);
    let f_u = add3d(scale3d(e1, d00), scale3d(e2, d10));
    let f_v = add3d(scale3d(e1, d01), scale3d(e2, d11));

    let mut energy = 0.0_f64;
    let mut grads = [[0.0; 3]; 3];
    let mut hess = [[mat3_zero(); 3]; 3];

    let axes = [
        (f_u, bu, 1.0 + (c.strain_limit_u as f64).max(1e-4)),
        (f_v, bv, 1.0 + (c.strain_limit_v as f64).max(1e-4)),
    ];

    for (f_dir, b_w, s_max) in axes {
        let s = norm3d(f_dir);
        let delta = s - s_max;
        if delta > 0.0 && s > 1e-10 {
            let f_hat = scale3d(f_dir, 1.0 / s);
            let coef = lambda_prime * a;
            energy += coef * delta * delta * delta;
            let g_f = scale3d(f_hat, 3.0 * coef * delta * delta);
            // d^2 Psi / df^2 = 6*coef*delta * f_hat f_hat^T + 3*coef*(delta^2 / s) * (I - f_hat f_hat^T)
            // Both eigenvalues are strictly positive for delta > 0 -> naturally PSD!
            let k_para = 6.0 * coef * delta;
            let k_perp = 3.0 * coef * (delta * delta) / s;
            let ff = mat3_outer(f_hat, f_hat, 1.0);
            let h_f = mat3_add(
                mat3_scale(ff, k_para),
                mat3_scale(mat3_sub(mat3_diag(1.0), ff), k_perp),
            );
            for alpha in 0..3 {
                grads[alpha] = add3d(grads[alpha], scale3d(g_f, b_w[alpha]));
                for beta in 0..3 {
                    hess[alpha][beta] =
                        mat3_add(hess[alpha][beta], mat3_scale(h_f, b_w[alpha] * b_w[beta]));
                }
            }
        }
    }

    (energy, grads, hess)
}

/// During Stage-1 soft-stitching (`weld_stage == 0`), keep non-flat internal-line fold targets
/// relaxed so panels close and weld cleanly across open seams before pleats/darts/lapels fold
/// in Stage 2 (`weld_stage == 1`).
#[inline]
pub(crate) fn active_bend_for_stage(bc: &BendConstraintPod, weld_stage: u32) -> BendConstraintPod {
    if weld_stage == 0 && bc.is_seam_fold == 1 && bc.rest_angle.abs() > 1e-4 {
        let mut flat = *bc;
        flat.rest_angle = 0.0;
        flat.bend_stiff = flat.bend_stiff.min(0.05);
        flat
    } else {
        *bc
    }
}

/// Evaluate discrete dihedral bending energy (with `C^1` buckling stiffness dropoff),
/// exact per-vertex gradients `[g0, g1, g2, g3]`, and Gauss-Newton PSD 3x3 diagonal blocks.
pub fn eval_bend_energy_grad_hess(
    b: &BendConstraintPod,
    p0: Vec3d,
    p1: Vec3d,
    p2: Vec3d,
    p3: Vec3d,
) -> Option<(f64, [Vec3d; 4], [Mat3d; 4])> {
    let k0 = b.bend_stiff as f64;
    if k0 <= 1e-12 {
        return None;
    }
    let e = sub3d(p1, p0);
    let e_len = norm3d(e);
    if e_len < 1e-8 {
        return None;
    }
    let e_hat = scale3d(e, 1.0 / e_len);
    let n1 = cross3d(e, sub3d(p2, p0));
    let n2 = cross3d(sub3d(p3, p0), e);
    let n1_len2 = norm2_3d(n1);
    let n2_len2 = norm2_3d(n2);
    if n1_len2 < 1e-16 || n2_len2 < 1e-16 {
        return None;
    }
    let n1h = scale3d(n1, 1.0 / n1_len2.sqrt());
    let n2h = scale3d(n2, 1.0 / n2_len2.sqrt());
    let cos_a = dot3d(n1h, n2h).clamp(-1.0, 1.0);
    let sin_a = dot3d(cross3d(n1h, n2h), e_hat);
    let phi = sin_a.atan2(cos_a);

    let mut dphi = phi - b.rest_angle as f64;
    if dphi > std::f64::consts::PI {
        dphi -= std::f64::consts::TAU;
    } else if dphi < -std::f64::consts::PI {
        dphi += std::f64::consts::TAU;
    }

    let len_scale = (b.rest_edge_len as f64).max(1e-3);
    let phi_b = (b.buckling_angle_rad as f64).max(1e-4);
    let r_b = (b.buckling_stiffness as f64).clamp(0.01, 1.0);
    let abs_dphi = dphi.abs();

    let (energy, dpsi_dphi, ddpsi_ddphi) = if abs_dphi <= phi_b {
        (
            0.5 * k0 * len_scale * dphi * dphi,
            k0 * len_scale * dphi,
            k0 * len_scale,
        )
    } else {
        let sgn = dphi.signum();
        let excess = abs_dphi - phi_b;
        let e_val = len_scale
            * (0.5 * k0 * phi_b * phi_b + k0 * phi_b * excess + 0.5 * k0 * r_b * excess * excess);
        let dp = sgn * len_scale * (k0 * phi_b + k0 * r_b * excess);
        let ddp = k0 * r_b * len_scale;
        (e_val, dp, ddp)
    };

    let g2 = scale3d(n1, -e_len / n1_len2);
    let g3 = scale3d(n2, -e_len / n2_len2);
    let c0_1 = dot3d(sub3d(p2, p1), e_hat) / e_len;
    let c0_2 = dot3d(sub3d(p3, p1), e_hat) / e_len;
    let c1_1 = -dot3d(sub3d(p2, p0), e_hat) / e_len;
    let c1_2 = -dot3d(sub3d(p3, p0), e_hat) / e_len;
    let g0 = add3d(scale3d(g2, c0_1), scale3d(g3, c0_2));
    let g1 = add3d(scale3d(g2, c1_1), scale3d(g3, c1_2));

    let g_phi = [g0, g1, g2, g3];
    let grads = [
        scale3d(g_phi[0], dpsi_dphi),
        scale3d(g_phi[1], dpsi_dphi),
        scale3d(g_phi[2], dpsi_dphi),
        scale3d(g_phi[3], dpsi_dphi),
    ];
    let hess_diag = [
        mat3_outer(g_phi[0], g_phi[0], ddpsi_ddphi),
        mat3_outer(g_phi[1], g_phi[1], ddpsi_ddphi),
        mat3_outer(g_phi[2], g_phi[2], ddpsi_ddphi),
        mat3_outer(g_phi[3], g_phi[3], ddpsi_ddphi),
    ];
    Some((energy, grads, hess_diag))
}

/// Evaluate AVBD Augmented Lagrangian energy, gradient, diagonal Hessian `H_aa`, and
/// off-diagonal coupling `H_ab` for a seam constraint `(v_a, v_b)`.
pub fn eval_seam_avbd_term(
    sc: &SeamConstraintPod,
    pa: Vec3d,
    pb: Vec3d,
    dual: Vec3d,
    beta: f64,
    welded: bool,
) -> (f64, Vec3d, Vec3d, Mat3d, Mat3d) {
    if welded && sc.weld_ready == 1 && sc.is_elastic == 0 && sc.is_taped == 0 {
        return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
    }
    let diff = sub3d(pa, pb);
    if sc.rest_len <= 1e-6 {
        // Hard weld / stitch: smooth 3D vector constraint C = x_a - x_b
        let f_vec = add3d(dual, scale3d(diff, beta));
        let energy = dot3d(dual, diff) + 0.5 * beta * norm2_3d(diff);
        let h_aa = mat3_diag(beta);
        let h_ab = mat3_diag(-beta);
        (energy, f_vec, scale3d(f_vec, -1.0), h_aa, h_ab)
    } else {
        let len = norm3d(diff);
        if len < 1e-10 {
            return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
        }
        let c_val = len - sc.rest_len as f64;
        if sc.is_taped == 1 && sc.is_elastic == 0 && c_val <= 0.0 {
            return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
        }
        let lam_s = dual[0];
        let f_s = lam_s + beta * c_val;
        if sc.is_taped == 1 && sc.is_elastic == 0 && f_s <= 0.0 {
            return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
        }
        let n = scale3d(diff, 1.0 / len);
        let energy = lam_s * c_val + 0.5 * beta * c_val * c_val;
        let g_a = scale3d(n, f_s);
        let nn = mat3_outer(n, n, 1.0);
        let k_perp = (f_s / len).max(0.0);
        let h_aa = mat3_add(
            mat3_scale(nn, beta),
            mat3_scale(mat3_sub(mat3_diag(1.0), nn), k_perp),
        );
        let h_ab = mat3_scale(h_aa, -1.0);
        (energy, g_a, scale3d(g_a, -1.0), h_aa, h_ab)
    }
}

/// Evaluate AVBD unilateral distance constraint for an engaged button closure.
pub fn eval_button_avbd_term(
    btn: &ButtonConstraintPod,
    pa: Vec3d,
    pb: Vec3d,
    dual: f64,
    beta: f64,
) -> (f64, Vec3d, Vec3d, Mat3d, Mat3d) {
    if btn.engaged == 0 {
        return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
    }
    let diff = sub3d(pa, pb);
    let len = norm3d(diff);
    let target = ((btn.radius_m * 0.25).max(5e-4)) as f64;
    if len <= 1e-10 {
        return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
    }
    let c_val = len - target;
    let f_s = dual + beta * c_val;
    if f_s <= 0.0 {
        return (0.0, [0.0; 3], [0.0; 3], mat3_zero(), mat3_zero());
    }
    let n = scale3d(diff, 1.0 / len);
    let energy = dual * c_val + 0.5 * beta * c_val * c_val;
    let g_a = scale3d(n, f_s);
    let nn = mat3_outer(n, n, 1.0);
    let h_aa = mat3_add(
        mat3_scale(nn, beta),
        mat3_scale(mat3_sub(mat3_diag(1.0), nn), (f_s / len).max(0.0)),
    );
    (energy, g_a, scale3d(g_a, -1.0), h_aa, mat3_scale(h_aa, -1.0))
}

/// Compute target anchor position for an `AttachConstraintPod`.
#[inline]
pub fn attach_target_point(
    ac: &AttachConstraintPod,
    cur: [f32; 3],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
) -> Option<(Vec3d, [f32; 3])> {
    let ti = ac.body_tri as usize;
    if ti >= body_tris.len() {
        return None;
    }
    let [a, b, c] = body_tris[ti];
    let p0 = body_verts[a as usize];
    let p1 = body_verts[b as usize];
    let p2 = body_verts[c as usize];
    let (closest, new_bary, normal) = closest_point_on_triangle(cur, p0, p1, p2);
    let slide = ac.sliding_rate.clamp(0.0, 1.0) as f64;
    let anchored = [
        (p0[0] * ac.bary[0] + p1[0] * ac.bary[1] + p2[0] * ac.bary[2]) as f64,
        (p0[1] * ac.bary[0] + p1[1] * ac.bary[1] + p2[1] * ac.bary[2]) as f64,
        (p0[2] * ac.bary[0] + p1[2] * ac.bary[1] + p2[2] * ac.bary[2]) as f64,
    ];
    let surf = add3d(
        scale3d(anchored, 1.0 - slide),
        scale3d(v3_from_f32(closest), slide),
    );
    let target = add3d(surf, scale3d(v3_from_f32(normal), ac.offset_m as f64));
    let blended_bary = [
        ac.bary[0] * (1.0 - slide as f32) + new_bary[0] * (slide as f32),
        ac.bary[1] * (1.0 - slide as f32) + new_bary[1] * (slide as f32),
        ac.bary[2] * (1.0 - slide as f32) + new_bary[2] * (slide as f32),
    ];
    Some((target, blended_bary))
}

/// Evaluate exact quadratic energy, gradient, and PSD 3x3 Hessian for an MD Pin or Panel-to-Avatar Tack.
#[inline]
pub fn eval_pin_tack_avbd_term(pt: &CompiledPinTack, xi: Vec3d) -> (f64, Vec3d, Mat3d) {
    let target = v3_from_f32(pt.target);
    let k = (pt.stiffness as f64).max(1_000.0);
    let diff = sub3d(xi, target);
    if pt.rest_len_m <= 1e-6 {
        let e = 0.5 * k * norm2_3d(diff);
        let g = scale3d(diff, k);
        let h = mat3_diag(k);
        (e, g, h)
    } else {
        let len = norm3d(diff);
        if len < 1e-10 {
            return (0.0, [0.0; 3], mat3_zero());
        }
        let c = len - pt.rest_len_m as f64;
        let n = scale3d(diff, 1.0 / len);
        let e = 0.5 * k * c * c;
        let g = scale3d(n, k * c);
        let nn = mat3_outer(n, n, 1.0);
        let k_perp = (k * c / len).max(0.0);
        let h = mat3_add(
            mat3_scale(nn, k),
            mat3_scale(mat3_sub(mat3_diag(1.0), nn), k_perp),
        );
        (e, g, h)
    }
}

/// Evaluate total incremental potential energy `E(x)` (inertia + StVK + I_5 + bending +
/// AVBD seams/buttons/attaches/pin-tacks + active contacts) for energy-monotone PAA safeguarding.
#[allow(clippy::too_many_arguments)]
fn eval_total_incremental_energy(
    pos: &[[f32; 3]],
    prev_pos: &[[f32; 3]],
    inertia_y: &[Vec3d],
    inv_mass: &[f32],
    tris: &[TriStvkConstraintPod],
    bends: &[BendConstraintPod],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &[AttachConstraintPod],
    pin_tacks: &[CompiledPinTack],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    avbd_state: &AvbdSolverState,
    welded: bool,
    h: f64,
    mu: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
) -> f64 {
    let inv_h2 = 1.0 / (h * h).max(1e-12);
    let mut e_tot = 0.0_f64;

    // 1. Inertia energy
    for i in 0..pos.len() {
        let w = inv_mass[i] as f64;
        if w > 0.0 {
            let m = 1.0 / w;
            let diff = sub3d(v3_from_f32(pos[i]), inertia_y[i]);
            e_tot += 0.5 * m * inv_h2 * norm2_3d(diff);
        }
    }

    // 2. StVK + Cubic I_5 membrane energy
    let use_i5 = cfg.strain_model == StrainLimitModel::CubicInexactI5;
    let i5_w = cfg.i5_strain_weight as f64;
    for tc in tris {
        let x0 = v3_from_f32(pos[tc.v[0] as usize]);
        let x1 = v3_from_f32(pos[tc.v[1] as usize]);
        let x2 = v3_from_f32(pos[tc.v[2] as usize]);
        let (e_stvk, _, _, _, _) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, true);
        e_tot += e_stvk;
        if use_i5 {
            let (e_i5, _, _) = eval_tri_i5_energy_grad_hess(tc, x0, x1, x2, i5_w);
            e_tot += e_i5;
        }
    }

    // 3. Bending energy
    for bc in bends {
        let bc_eff = active_bend_for_stage(bc, params.weld_stage);
        let p0 = v3_from_f32(pos[bc_eff.v[0] as usize]);
        let p1 = v3_from_f32(pos[bc_eff.v[1] as usize]);
        let p2 = v3_from_f32(pos[bc_eff.v[2] as usize]);
        let p3 = v3_from_f32(pos[bc_eff.v[3] as usize]);
        if let Some((eb, _, _)) = eval_bend_energy_grad_hess(&bc_eff, p0, p1, p2, p3) {
            e_tot += eb;
        }
    }

    // 4. AVBD seam energy
    for (si, sc) in seams.iter().enumerate() {
        let (dual, beta) = avbd_state.seam_duals[si];
        let pa = v3_from_f32(pos[sc.v_a as usize]);
        let pb = v3_from_f32(pos[sc.v_b as usize]);
        let (es, _, _, _, _) = eval_seam_avbd_term(sc, pa, pb, dual, beta, welded);
        e_tot += es;
    }

    // 5. AVBD button energy
    for (bi, btn) in buttons.iter().enumerate() {
        let (dual, beta) = avbd_state.button_duals[bi];
        let pa = v3_from_f32(pos[btn.v_button as usize]);
        let pb = v3_from_f32(pos[btn.v_hole as usize]);
        let (eb, _, _, _, _) = eval_button_avbd_term(btn, pa, pb, dual, beta);
        e_tot += eb;
    }

    // 6. AVBD attach energy
    for (ai, ac) in attaches.iter().enumerate() {
        let vi = ac.cloth_v as usize;
        if inv_mass[vi] <= 0.0 {
            continue;
        }
        if let Some((target, _)) = attach_target_point(ac, pos[vi], body_verts, body_tris) {
            let (dual, beta) = avbd_state.attach_duals[ai];
            let k_eff = beta * (ac.stiffness.clamp(0.01, 1.0) as f64);
            let diff = sub3d(v3_from_f32(pos[vi]), target);
            e_tot += dot3d(dual, diff) + 0.5 * k_eff * norm2_3d(diff);
        }
    }

    // 6b. MD Pin & Panel-to-Avatar Tack energy
    for pt in pin_tacks {
        let vi = pt.cloth_v as usize;
        if vi < pos.len() && inv_mass[vi] > 0.0 {
            let (ep, _, _) = eval_pin_tack_avbd_term(pt, v3_from_f32(pos[vi]));
            e_tot += ep;
        }
    }

    // 7. Contact + friction energy
    for c in &avbd_state.contact_state.active_contacts {
        let vi = c.cloth_v;
        let w = inv_mass[vi] as f64;
        if w <= 0.0 {
            continue;
        }
        let (ec, _, _) = eval_contact_vertex_term(
            c,
            v3_from_f32(pos[vi]),
            v3_from_f32(prev_pos[vi]),
            1.0 / w,
            h,
            mu,
            params,
            cfg,
            true,
        );
        e_tot += ec;
    }

    e_tot
}

/// Solve small dense `k x k` linear system `A x = b` (`k <= 8`) via Gaussian elimination
/// with partial pivoting in `f64` for Periodic Anderson Acceleration mixing weights.
fn solve_small_dense_f64(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let k = b.len();
    if k == 0 {
        return Some(Vec::new());
    }
    for col in 0..k {
        let mut piv = col;
        let mut max_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_val {
                max_val = v;
                piv = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-24 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..k {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for j in (col + 1)..k {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; k];
    for row in (0..k).rev() {
        let mut sum = b[row];
        for j in (row + 1)..k {
            sum -= a[row][j] * x[j];
        }
        let diag = a[row][row];
        if !diag.is_finite() || diag.abs() < 1e-24 {
            return None;
        }
        x[row] = sum / diag;
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Evaluate local vertex diagonal Hessian `H_ii` (for precomputing `H_jj^{-1}` in SchurVBD).
#[allow(clippy::too_many_arguments)]
fn compute_vertex_diag_hessian(
    vi: usize,
    pos: &[[f32; 3]],
    prev_pos: &[[f32; 3]],
    inv_mass: &[f32],
    tris: &[TriStvkConstraintPod],
    bends: &[BendConstraintPod],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &[AttachConstraintPod],
    pin_tacks: &[CompiledPinTack],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    avbd_state: &AvbdSolverState,
    welded: bool,
    h: f64,
    gamma_r_over_h: f64,
    mu: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
) -> Mat3d {
    let w = inv_mass[vi] as f64;
    if w <= 0.0 {
        return mat3_zero();
    }
    let m_i = 1.0 / w;
    let inv_h2 = 1.0 / (h * h).max(1e-12);
    let mut h_el = mat3_zero();
    let mut h_other = mat3_diag(m_i * inv_h2);

    let use_i5 = cfg.strain_model == StrainLimitModel::CubicInexactI5;
    let i5_w = cfg.i5_strain_weight as f64;

    for &(ti, slot) in &avbd_state.coloring.inc_tris[vi] {
        let tc = &tris[ti];
        let x0 = v3_from_f32(pos[tc.v[0] as usize]);
        let x1 = v3_from_f32(pos[tc.v[1] as usize]);
        let x2 = v3_from_f32(pos[tc.v[2] as usize]);
        let (_, _, h_stvk, _, _) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, true);
        let s = slot as usize;
        h_el = mat3_add(h_el, h_stvk[s][s]);
        if use_i5 {
            let (_, _, h_i5) = eval_tri_i5_energy_grad_hess(tc, x0, x1, x2, i5_w);
            h_el = mat3_add(h_el, h_i5[s][s]);
        }
    }

    for &(bi, slot) in &avbd_state.coloring.inc_bends[vi] {
        let bc = active_bend_for_stage(&bends[bi], params.weld_stage);
        let p0 = v3_from_f32(pos[bc.v[0] as usize]);
        let p1 = v3_from_f32(pos[bc.v[1] as usize]);
        let p2 = v3_from_f32(pos[bc.v[2] as usize]);
        let p3 = v3_from_f32(pos[bc.v[3] as usize]);
        if let Some((_, _, h_b)) = eval_bend_energy_grad_hess(&bc, p0, p1, p2, p3) {
            h_el = mat3_add(h_el, h_b[slot as usize]);
        }
    }

    for &(si, _is_a) in &avbd_state.coloring.inc_seams[vi] {
        let sc = &seams[si];
        let (dual, beta) = avbd_state.seam_duals[si];
        let pa = v3_from_f32(pos[sc.v_a as usize]);
        let pb = v3_from_f32(pos[sc.v_b as usize]);
        let (_, _, _, h_aa, _) = eval_seam_avbd_term(sc, pa, pb, dual, beta, welded);
        h_other = mat3_add(h_other, h_aa);
    }

    for &(bi, _is_btn) in &avbd_state.coloring.inc_buttons[vi] {
        let btn = &buttons[bi];
        let (dual, beta) = avbd_state.button_duals[bi];
        let pa = v3_from_f32(pos[btn.v_button as usize]);
        let pb = v3_from_f32(pos[btn.v_hole as usize]);
        let (_, _, _, h_aa, _) = eval_button_avbd_term(btn, pa, pb, dual, beta);
        h_other = mat3_add(h_other, h_aa);
    }

    for &ai in &avbd_state.coloring.inc_attaches[vi] {
        let ac = &attaches[ai];
        if (ac.body_tri as usize) < body_tris.len() {
            let (_, beta) = avbd_state.attach_duals[ai];
            let k_eff = beta * (ac.stiffness.clamp(0.01, 1.0) as f64);
            h_other = mat3_add(h_other, mat3_diag(k_eff));
        }
    }

    let xi = v3_from_f32(pos[vi]);
    let xpi = v3_from_f32(prev_pos[vi]);
    for pt in pin_tacks {
        if pt.cloth_v as usize == vi {
            let (_, _, h_pt) = eval_pin_tack_avbd_term(pt, xi);
            h_other = mat3_add(h_other, h_pt);
        }
    }
    for &ci in avbd_state.contact_state.contacts_for_vertex(vi) {
        let c = &avbd_state.contact_state.active_contacts[ci];
        let (_, _, h_c) = eval_contact_vertex_term(c, xi, xpi, m_i, h, mu, params, cfg, true);
        h_other = mat3_add(h_other, h_c);
    }

    let _ = body_verts;
    let h_tot = mat3_add(h_other, mat3_scale(h_el, 1.0 + gamma_r_over_h));
    project_sym_3x3_spd(h_tot, 0.25 * m_i * inv_h2)
}

/// Evaluate local vertex gradient, diagonal Hessian, elastic diagonal Hessian, and
/// accumulated off-diagonal neighbor blocks `H_ij` for SchurVBD.
#[allow(clippy::too_many_arguments)]
fn eval_vertex_avbd_block(
    vi: usize,
    pos: &[[f32; 3]],
    prev_pos: &[[f32; 3]],
    inertia_y: &[Vec3d],
    inv_mass: &[f32],
    tris: &[TriStvkConstraintPod],
    bends: &[BendConstraintPod],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &[AttachConstraintPod],
    pin_tacks: &[CompiledPinTack],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    avbd_state: &AvbdSolverState,
    welded: bool,
    h: f64,
    gamma_r_over_h: f64,
    mu: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
    collect_off_diag: bool,
    off_diag: &mut Vec<(usize, Mat3d)>,
) -> (Vec3d, Mat3d) {
    off_diag.clear();
    let w = inv_mass[vi] as f64;
    if w <= 0.0 {
        return ([0.0; 3], mat3_zero());
    }
    let m_i = 1.0 / w;
    let inv_h2 = 1.0 / (h * h).max(1e-12);
    let xi = v3_from_f32(pos[vi]);
    let xpi = v3_from_f32(prev_pos[vi]);

    // Inertia
    let mut g_i = scale3d(sub3d(xi, inertia_y[vi]), m_i * inv_h2);
    let mut h_other = mat3_diag(m_i * inv_h2);
    let mut h_el = mat3_zero();

    let add_off = |nbr: usize, block: Mat3d, list: &mut Vec<(usize, Mat3d)>| {
        if inv_mass[nbr] <= 0.0 {
            return;
        }
        for (k, mat) in list.iter_mut() {
            if *k == nbr {
                *mat = mat3_add(*mat, block);
                return;
            }
        }
        list.push((nbr, block));
    };

    let use_i5 = cfg.strain_model == StrainLimitModel::CubicInexactI5;
    let i5_w = cfg.i5_strain_weight as f64;

    // 1. StVK + Cubic I_5 triangles
    for &(ti, slot) in &avbd_state.coloring.inc_tris[vi] {
        let tc = &tris[ti];
        let x0 = v3_from_f32(pos[tc.v[0] as usize]);
        let x1 = v3_from_f32(pos[tc.v[1] as usize]);
        let x2 = v3_from_f32(pos[tc.v[2] as usize]);
        let s = slot as usize;

        let (_, g_stvk, h_stvk, _, _) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, true);
        g_i = add3d(g_i, g_stvk[s]);
        h_el = mat3_add(h_el, h_stvk[s][s]);
        if collect_off_diag {
            for beta in 0..3 {
                if beta != s {
                    add_off(tc.v[beta] as usize, h_stvk[s][beta], off_diag);
                }
            }
        }
        if use_i5 {
            let (_, g_i5, h_i5) = eval_tri_i5_energy_grad_hess(tc, x0, x1, x2, i5_w);
            g_i = add3d(g_i, g_i5[s]);
            h_el = mat3_add(h_el, h_i5[s][s]);
            if collect_off_diag {
                for beta in 0..3 {
                    if beta != s {
                        add_off(tc.v[beta] as usize, h_i5[s][beta], off_diag);
                    }
                }
            }
        }
    }

    // 2. Discrete bending with buckling
    for &(bi, slot) in &avbd_state.coloring.inc_bends[vi] {
        let bc = active_bend_for_stage(&bends[bi], params.weld_stage);
        let p0 = v3_from_f32(pos[bc.v[0] as usize]);
        let p1 = v3_from_f32(pos[bc.v[1] as usize]);
        let p2 = v3_from_f32(pos[bc.v[2] as usize]);
        let p3 = v3_from_f32(pos[bc.v[3] as usize]);
        if let Some((_, g_b, h_b)) = eval_bend_energy_grad_hess(&bc, p0, p1, p2, p3) {
            let s = slot as usize;
            g_i = add3d(g_i, g_b[s]);
            h_el = mat3_add(h_el, h_b[s]);
        }
    }

    // 3. Simplified local Rayleigh damping: (gamma_R / h) * H_ii^elastic * (x_i - x_i^n)
    if gamma_r_over_h > 0.0 {
        let h_el_psd = project_sym_3x3_spd(h_el, 0.0);
        let dx_n = sub3d(xi, xpi);
        let g_damp = scale3d(crate::math::mat3_mul_vec(h_el_psd, dx_n), gamma_r_over_h);
        g_i = add3d(g_i, g_damp);
        h_other = mat3_add(h_other, mat3_scale(h_el_psd, gamma_r_over_h));
    }

    // 4. AVBD seams
    for &(si, is_a) in &avbd_state.coloring.inc_seams[vi] {
        let sc = &seams[si];
        let (dual, beta) = avbd_state.seam_duals[si];
        let pa = v3_from_f32(pos[sc.v_a as usize]);
        let pb = v3_from_f32(pos[sc.v_b as usize]);
        let (_, g_a, g_b, h_aa, h_ab) = eval_seam_avbd_term(sc, pa, pb, dual, beta, welded);
        g_i = add3d(g_i, if is_a { g_a } else { g_b });
        h_other = mat3_add(h_other, h_aa);
        if collect_off_diag {
            let nbr = if is_a {
                sc.v_b as usize
            } else {
                sc.v_a as usize
            };
            add_off(nbr, h_ab, off_diag);
        }
    }

    // 5. AVBD buttons
    for &(bi, is_btn) in &avbd_state.coloring.inc_buttons[vi] {
        let btn = &buttons[bi];
        let (dual, beta) = avbd_state.button_duals[bi];
        let pa = v3_from_f32(pos[btn.v_button as usize]);
        let pb = v3_from_f32(pos[btn.v_hole as usize]);
        let (_, g_a, g_b, h_aa, h_ab) = eval_button_avbd_term(btn, pa, pb, dual, beta);
        g_i = add3d(g_i, if is_btn { g_a } else { g_b });
        h_other = mat3_add(h_other, h_aa);
        if collect_off_diag {
            let nbr = if is_btn {
                btn.v_hole as usize
            } else {
                btn.v_button as usize
            };
            add_off(nbr, h_ab, off_diag);
        }
    }

    // 6. AVBD body attachments
    for &ai in &avbd_state.coloring.inc_attaches[vi] {
        let ac = &attaches[ai];
        if let Some((target, _)) = attach_target_point(ac, pos[vi], body_verts, body_tris) {
            let (dual, beta) = avbd_state.attach_duals[ai];
            let k_eff = beta * (ac.stiffness.clamp(0.01, 1.0) as f64);
            let diff = sub3d(xi, target);
            g_i = add3d(g_i, add3d(dual, scale3d(diff, k_eff)));
            h_other = mat3_add(h_other, mat3_diag(k_eff));
        }
    }

    // 6b. MD Pins & Panel-to-Avatar Tacks
    for pt in pin_tacks {
        if pt.cloth_v as usize == vi {
            let (_, g_pt, h_pt) = eval_pin_tack_avbd_term(pt, xi);
            g_i = add3d(g_i, g_pt);
            h_other = mat3_add(h_other, h_pt);
        }
    }

    // 7. Contact barrier / CCD inequality + lagged IPC Coulomb friction
    for &ci in avbd_state.contact_state.contacts_for_vertex(vi) {
        let c = &avbd_state.contact_state.active_contacts[ci];
        let (_, g_c, h_c) = eval_contact_vertex_term(c, xi, xpi, m_i, h, mu, params, cfg, true);
        g_i = add3d(g_i, g_c);
        h_other = mat3_add(h_other, h_c);
    }

    let h_ii = mat3_sym(mat3_add(h_other, h_el));
    (g_i, h_ii)
}

/// Update AVBD dual multipliers & adaptive penalties for seams, buttons, attachments, and contacts.
#[allow(clippy::too_many_arguments)]
fn update_avbd_duals(
    pos: &[[f32; 3]],
    inv_mass: &[f32],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &mut [AttachConstraintPod],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    avbd_state: &mut AvbdSolverState,
    welded: bool,
    h: f64,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
) {
    let beta_max = cfg.avbd_beta_max as f64;

    // 1. Seams
    for (si, sc) in seams.iter().enumerate() {
        if welded && sc.weld_ready == 1 && sc.is_elastic == 0 && sc.is_taped == 0 {
            continue;
        }
        let (dual, beta) = &mut avbd_state.seam_duals[si];
        let pa = v3_from_f32(pos[sc.v_a as usize]);
        let pb = v3_from_f32(pos[sc.v_b as usize]);
        let diff = sub3d(pa, pb);
        // For explicitly soft elastic seams with large compliance, cap penalty near 1/compliance;
        // for hard seams (compliance <= 1e-4 or weld_ready), allow full AL escalation to beta_max.
        let seam_beta_cap = if sc.is_elastic == 1 && sc.compliance > 1e-4 {
            (1.0 / (sc.compliance as f64)).min(beta_max)
        } else {
            beta_max
        };
        if sc.rest_len <= 1e-6 {
            dual[0] += *beta * diff[0];
            dual[1] += *beta * diff[1];
            dual[2] += *beta * diff[2];
            if norm3d(diff) > 1e-5 {
                *beta = (*beta * 1.5).min(seam_beta_cap);
            }
        } else {
            let len = norm3d(diff);
            let c_val = len - sc.rest_len as f64;
            if sc.is_taped == 1 && sc.is_elastic == 0 {
                dual[0] = (dual[0] + *beta * c_val).max(0.0);
                if c_val > 1e-5 {
                    *beta = (*beta * 1.5).min(seam_beta_cap);
                }
            } else {
                dual[0] += *beta * c_val;
                if c_val.abs() > 1e-5 {
                    *beta = (*beta * 1.5).min(seam_beta_cap);
                }
            }
        }
    }

    // 2. Buttons
    for (bi, btn) in buttons.iter().enumerate() {
        if btn.engaged == 0 {
            continue;
        }
        let (dual, beta) = &mut avbd_state.button_duals[bi];
        let pa = v3_from_f32(pos[btn.v_button as usize]);
        let pb = v3_from_f32(pos[btn.v_hole as usize]);
        let len = norm3d(sub3d(pa, pb));
        let target = ((btn.radius_m * 0.25).max(5e-4)) as f64;
        let c_val = len - target;
        *dual = (*dual + *beta * c_val).max(0.0);
        if c_val > 1e-5 {
            *beta = (*beta * 1.5).min(beta_max);
        }
    }

    // 3. Body attachments (also advance sliding barycentric coordinates)
    for (ai, ac) in attaches.iter_mut().enumerate() {
        let vi = ac.cloth_v as usize;
        if inv_mass[vi] <= 0.0 {
            continue;
        }
        if let Some((target, new_bary)) = attach_target_point(ac, pos[vi], body_verts, body_tris) {
            let (dual, beta) = &mut avbd_state.attach_duals[ai];
            let k_eff = *beta * (ac.stiffness.clamp(0.01, 1.0) as f64);
            let diff = sub3d(v3_from_f32(pos[vi]), target);
            dual[0] += k_eff * diff[0];
            dual[1] += k_eff * diff[1];
            dual[2] += k_eff * diff[2];
            if norm3d(diff) > 1e-5 {
                *beta = (*beta * 1.5).min(beta_max);
            }
            ac.bary = new_bary;
        }
    }

    // 4. Active contacts
    update_contact_duals_v3(pos, inv_mass, h, params, cfg, &mut avbd_state.contact_state);
}

/// Update bending plasticity after a substep (preserving parity with v0.2.0 buckling plasticity).
fn update_bend_plasticity(bends: &mut [BendConstraintPod], pos: &[[f32; 3]]) {
    for bc in bends {
        if bc.plastic_rate <= 0.0 {
            continue;
        }
        let Some(phi) = signed_dihedral_angle(
            pos[bc.v[0] as usize],
            pos[bc.v[1] as usize],
            pos[bc.v[2] as usize],
            pos[bc.v[3] as usize],
        ) else {
            continue;
        };
        let mut dphi = phi - bc.rest_angle;
        if dphi > std::f32::consts::PI {
            dphi -= std::f32::consts::TAU;
        } else if dphi < -std::f32::consts::PI {
            dphi += std::f32::consts::TAU;
        }
        let abs_dphi = dphi.abs();
        if abs_dphi > bc.plastic_thresh_rad {
            let excess = abs_dphi - bc.plastic_thresh_rad;
            let shift = excess * bc.plastic_rate.clamp(0.0, 1.0) * dphi.signum();
            bc.rest_angle =
                (bc.rest_angle + shift).clamp(-std::f32::consts::PI, std::f32::consts::PI);
            bc.plastic_thresh_rad += excess * bc.plastic_hardening.max(0.0) * bc.plastic_rate;
        }
    }
}

/// Compute static force residual norm `||g_free||_2` and total static potential energy `U(x)`
/// (StVK + Cubic I_5 + bending + gravity; useful for convergence verification and diagnostics).
#[allow(clippy::too_many_arguments)]
pub fn compute_static_residual_and_energy(
    pos: &[[f32; 3]],
    inv_mass: &[f32],
    tris: &[TriStvkConstraintPod],
    bends: &[BendConstraintPod],
    seams: &[SeamConstraintPod],
    avbd_state: &AvbdSolverState,
    welded: bool,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
) -> (f64, f64) {
    let n = pos.len();
    let mut grad = vec![[0.0_f64; 3]; n];
    let mut energy = 0.0_f64;
    let grav = if params.weld_stage == 0 {
        [0.0_f64; 3]
    } else {
        v3_from_f32(params.gravity)
    };

    for i in 0..n {
        let w = inv_mass[i] as f64;
        if w > 0.0 {
            let m = 1.0 / w;
            let xi = v3_from_f32(pos[i]);
            energy -= m * dot3d(grav, xi);
            grad[i] = sub3d(grad[i], scale3d(grav, m));
        }
    }

    let use_i5 = cfg.strain_model == StrainLimitModel::CubicInexactI5;
    let i5_w = cfg.i5_strain_weight as f64;
    for tc in tris {
        let idx = [tc.v[0] as usize, tc.v[1] as usize, tc.v[2] as usize];
        let x0 = v3_from_f32(pos[idx[0]]);
        let x1 = v3_from_f32(pos[idx[1]]);
        let x2 = v3_from_f32(pos[idx[2]]);
        let (e_s, g_s, _, _, _) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, false);
        energy += e_s;
        for k in 0..3 {
            grad[idx[k]] = add3d(grad[idx[k]], g_s[k]);
        }
        if use_i5 {
            let (e_i5, g_i5, _) = eval_tri_i5_energy_grad_hess(tc, x0, x1, x2, i5_w);
            energy += e_i5;
            for k in 0..3 {
                grad[idx[k]] = add3d(grad[idx[k]], g_i5[k]);
            }
        }
    }

    for raw_bc in bends {
        let bc = active_bend_for_stage(raw_bc, params.weld_stage);
        let idx = [
            bc.v[0] as usize,
            bc.v[1] as usize,
            bc.v[2] as usize,
            bc.v[3] as usize,
        ];
        if let Some((eb, gb, _)) = eval_bend_energy_grad_hess(
            &bc,
            v3_from_f32(pos[idx[0]]),
            v3_from_f32(pos[idx[1]]),
            v3_from_f32(pos[idx[2]]),
            v3_from_f32(pos[idx[3]]),
        ) {
            energy += eb;
            for k in 0..4 {
                grad[idx[k]] = add3d(grad[idx[k]], gb[k]);
            }
        }
    }

    for (si, sc) in seams.iter().enumerate() {
        if si < avbd_state.seam_duals.len() {
            let (dual, beta) = avbd_state.seam_duals[si];
            let (es, ga, gb, _, _) = eval_seam_avbd_term(
                sc,
                v3_from_f32(pos[sc.v_a as usize]),
                v3_from_f32(pos[sc.v_b as usize]),
                dual,
                beta,
                welded,
            );
            energy += es;
            grad[sc.v_a as usize] = add3d(grad[sc.v_a as usize], ga);
            grad[sc.v_b as usize] = add3d(grad[sc.v_b as usize], gb);
        }
    }

    let mut res2 = 0.0_f64;
    for i in 0..n {
        if inv_mass[i] > 0.0 {
            res2 += norm2_3d(grad[i]);
        }
    }
    (res2.sqrt(), energy)
}

/// Execute one frame (`params.dt`) of the 2026–2027 `AvbdSchurPaa` cloth solver.
#[allow(clippy::too_many_arguments)]
pub fn step_avbd_schur_paa(
    pos: &mut [[f32; 3]],
    prev_pos: &mut [[f32; 3]],
    vel: &mut [[f32; 3]],
    inv_mass: &[f32],
    vertex_deactivated: &[bool],
    coll_radius: &[f32],
    uv: &[[f32; 2]],
    panel_ids: &[u32],
    layers: &[i32],
    triangles: &[[u32; 3]],
    tri_craft: &[TriCraftPod],
    solidify_rest_pos: &[[f32; 3]],
    panel_solidify_angle_strength: &[f32],
    tris: &[TriStvkConstraintPod],
    bends: &mut [BendConstraintPod],
    seams: &[SeamConstraintPod],
    buttons: &[ButtonConstraintPod],
    attaches: &mut [AttachConstraintPod],
    pin_tacks: &[CompiledPinTack],
    pressure_zones: &[PressureZoneSpec],
    pressure_zone_rest_volumes: &[f32],
    welded: bool,
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    body_bvh: &MortonLbvh,
    params: &SolverParamsPod,
    cfg: &SolverConfigV3,
    avbd_state: &mut AvbdSolverState,
    active_backend: u32,
) -> Result<DiagnosticsPod, crate::SolverError> {
    if !params.dt.is_finite() || params.dt <= 0.0 || params.substeps == 0 {
        return Err(crate::SolverError::InvalidParam(
            "dt must be > 0 and substeps >= 1".into(),
        ));
    }
    let t0 = Instant::now();
    let n_v = pos.len();
    let beta_init = cfg.avbd_beta_init as f64;
    let gamma_decay = (cfg.avbd_gamma as f64).clamp(0.0, 1.0);
    avbd_state.ensure_synced(n_v, tris, bends, seams, buttons, attaches, welded, beta_init);

    let substeps = params.substeps.max(1);
    let h = (params.dt / substeps as f32) as f64;
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    let grav = if params.weld_stage == 0 {
        [0.0_f64; 3]
    } else {
        v3_from_f32(params.gravity)
    };
    let vel_damp = (1.0 - params.damping.clamp(0.0, 0.99) as f64).max(0.01);
    // Local Rayleigh damping ratio gamma_R / h
    let gamma_r_over_h = (params.damping.clamp(0.0, 0.99) as f64) * 0.015;
    let mu = (0.35 * params.friction_scale.max(0.0)) as f64;

    let avbd_iters = cfg.avbd_iters.max(1) as usize;
    let schur_w = (cfg.schur_relaxation as f64).clamp(0.0, 0.98);
    let cheb_rho = (cfg.chebyshev_rho as f64).clamp(0.0, 0.995);
    let paa_k = cfg.paa_period_k as usize;
    let paa_m = (cfg.paa_history_m as usize).clamp(2, 8);

    let mut inertia_y = vec![[0.0_f64; 3]; n_v];
    let mut diag_h_inv = vec![mat3_zero(); n_v];
    let mut x_prev_iter = vec![[0.0_f32; 3]; n_v];
    let mut x_before_sweep = vec![[0.0_f32; 3]; n_v];
    let mut x_aa_cand = vec![[0.0_f32; 3]; n_v];

    // PAA history buffers: store `(x_k, r_k = F(x_k) - x_k)`
    let mut paa_x_hist: Vec<Vec<[f64; 3]>> = Vec::with_capacity(paa_m + 1);
    let mut paa_r_hist: Vec<Vec<[f64; 3]>> = Vec::with_capacity(paa_m + 1);

    let mut overflow_total = 0u32;
    let mut self_intersections = 0u32;

    for _sub in 0..substeps {
        avbd_state.warm_start_decay(gamma_decay, beta_init);
        prev_pos.copy_from_slice(pos);

        // 1. Predict inertia target y_i = x_i^n + h * v_i^n + h^2 * g and warm-start positions
        for i in 0..n_v {
            let x_n = v3_from_f32(prev_pos[i]);
            if inv_mass[i] > 0.0 {
                let v_n = scale3d(v3_from_f32(vel[i]), vel_damp);
                let y = add3d(x_n, add3d(scale3d(v_n, h), scale3d(grav, h * h)));
                inertia_y[i] = y;
                // Warm-start with predicted position
                pos[i] = v3_to_f32(y);
            } else {
                inertia_y[i] = x_n;
            }
        }

        // Apply closed-cavity Pressure & XPBD Volume inflation if present
        if !pressure_zones.is_empty() {
            apply_pressure_and_volume_constraints(
                pos,
                vel,
                inv_mass,
                triangles,
                tri_craft,
                pressure_zones,
                pressure_zone_rest_volumes,
                h as f32,
            );
            for i in 0..n_v {
                if inv_mass[i] > 0.0 {
                    inertia_y[i] = v3_from_f32(pos[i]);
                }
            }
        }

        // 2. Contact detection (BarrierFilteredThickness / BarrierFreeCcd / LongRangeSmoothDiff)
        detect_contacts_v3(
            pos,
            prev_pos,
            inv_mass,
            vertex_deactivated,
            coll_radius,
            uv,
            panel_ids,
            layers,
            triangles,
            &avbd_state.coloring.tri_one_ring,
            body_verts,
            body_tris,
            body_bvh,
            params,
            cfg,
            &mut avbd_state.contact_state,
        );
        overflow_total += avbd_state.contact_state.overflow_count;
        self_intersections = avbd_state.contact_state.self_penetrations;

        paa_x_hist.clear();
        paa_r_hist.clear();
        let mut cheb_omega = 1.0_f64;
        let mut cheb_step = 0usize;

        // 3. AVBD + Local Schur Relaxation + Chebyshev + Periodic Anderson Acceleration loop
        for iter in 0..avbd_iters {
            x_before_sweep.copy_from_slice(pos);

            // Precompute diagonal Hessian inverses H_jj^{-1} in parallel for SchurVBD
            if schur_w > 0.0 {
                let pos_ro: &[[f32; 3]] = pos;
                let prev_ro: &[[f32; 3]] = prev_pos;
                let avbd_ro: &AvbdSolverState = avbd_state;
                let bends_ro: &[BendConstraintPod] = bends;
                let attaches_ro: &[AttachConstraintPod] = attaches;
                diag_h_inv
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(j, slot)| {
                        if inv_mass[j] <= 0.0 {
                            *slot = mat3_zero();
                        } else {
                            let h_jj = compute_vertex_diag_hessian(
                                j,
                                pos_ro,
                                prev_ro,
                                inv_mass,
                                tris,
                                bends_ro,
                                seams,
                                buttons,
                                attaches_ro,
                                pin_tacks,
                                body_verts,
                                body_tris,
                                avbd_ro,
                                welded,
                                h,
                                gamma_r_over_h,
                                mu,
                                params,
                                cfg,
                            );
                            *slot = inv_sym_3x3_f64(h_jj).unwrap_or_else(mat3_zero);
                        }
                    });
            }

            // Conflict-free vertex-colored sweeps (parallelized per color class via Rayon)
            let num_colors = avbd_state.coloring.colors.len();
            for c_idx in 0..num_colors {
                let verts = &avbd_state.coloring.colors[c_idx];
                if verts.is_empty() {
                    continue;
                }
                let pos_ptr = SyncPosPtr::from_slice(pos);
                let pos_ro: &[[f32; 3]] = pos;
                let prev_ro: &[[f32; 3]] = prev_pos;
                let inertia_ro: &[Vec3d] = &inertia_y;
                let diag_inv_ro: &[Mat3d] = &diag_h_inv;
                let avbd_ro: &AvbdSolverState = avbd_state;
                let bends_ro: &[BendConstraintPod] = bends;
                let attaches_ro: &[AttachConstraintPod] = attaches;

                let run_vertex = |&v_u32: &u32| {
                    let vi = v_u32 as usize;
                    let w = inv_mass[vi] as f64;
                    if w <= 0.0 {
                        return;
                    }
                    let m_i = 1.0 / w;
                    let min_eig = 0.25 * m_i * inv_h2;
                    let mut off_diag: Vec<(usize, Mat3d)> = Vec::with_capacity(12);
                    let (g_i, h_ii) = eval_vertex_avbd_block(
                        vi,
                        pos_ro,
                        prev_ro,
                        inertia_ro,
                        inv_mass,
                        tris,
                        bends_ro,
                        seams,
                        buttons,
                        attaches_ro,
                        pin_tacks,
                        body_verts,
                        body_tris,
                        avbd_ro,
                        welded,
                        h,
                        gamma_r_over_h,
                        mu,
                        params,
                        cfg,
                        schur_w > 0.0,
                        &mut off_diag,
                    );

                    // Local Schur complement S_ii = H_ii - omega_schur * sum_j H_ij H_jj^{-1} H_ji
                    // Computed in the whitened H_ii^{1/2} metric so neighbor-neighbor overlap cannot
                    // drive S_ii indefinite or below Ostrowski's block Gauss-Seidel stability floor (> 0.5 H_ii),
                    // while still enforcing lambda_min(S_ii) >= 0.25 * m_i / h^2.
                    let s_ii = if schur_w > 0.0 && !off_diag.is_empty() {
                        let mut corr = mat3_zero();
                        for &(j, h_ij) in &off_diag {
                            let h_jj_inv = diag_inv_ro[j];
                            let tmp = mat3_mul(h_ij, h_jj_inv);
                            let term = mat3_mul(tmp, mat3_transpose(h_ij));
                            corr = mat3_add(corr, term);
                        }
                        let h_spd = project_sym_3x3_spd(h_ii, min_eig);
                        let (h_evals, v) = sym_3x3_eigen(h_spd);
                        let mut h_half = mat3_zero();
                        let mut h_inv_half = mat3_zero();
                        for k in 0..3 {
                            let lam = h_evals[k].max(min_eig);
                            let s_pos = lam.sqrt();
                            let s_inv = 1.0 / s_pos;
                            for r in 0..3 {
                                for c in 0..3 {
                                    let outer = v[r][k] * v[c][k];
                                    h_half[r][c] += s_pos * outer;
                                    h_inv_half[r][c] += s_inv * outer;
                                }
                            }
                        }
                        let c_spd = project_sym_3x3_spd(corr, 0.0);
                        let c_tilde = mat3_sym(mat3_mul(mat3_mul(h_inv_half, c_spd), h_inv_half));
                        let (mu_evals, u) = sym_3x3_eigen(c_tilde);
                        let omega_cap = (0.48 * schur_w).clamp(0.0, 0.46);
                        let mut inner = mat3_zero();
                        for k in 0..3 {
                            let mu_raw = mu_evals[k].max(0.0);
                            // Smoothly map raw neighbor-summed ratio to [0, 1)
                            let mu_eff = mu_raw / (1.0 + mu_raw);
                            let scale_k = (1.0 - omega_cap * mu_eff).clamp(0.54, 1.0);
                            for r in 0..3 {
                                for c in 0..3 {
                                    inner[r][c] += scale_k * u[r][k] * u[c][k];
                                }
                            }
                        }
                        let s_raw = mat3_sym(mat3_mul(mat3_mul(h_half, inner), h_half));
                        project_sym_3x3_spd(s_raw, min_eig)
                    } else {
                        project_sym_3x3_spd(h_ii, min_eig)
                    };

                    let neg_g = scale3d(g_i, -1.0);
                    let dx = solve_sym_3x3_f64(s_ii, neg_g)
                        .or_else(|| solve_sym_3x3_f64(project_sym_3x3_spd(h_ii, min_eig), neg_g))
                        .unwrap_or([0.0; 3]);
                    if dx[0].is_finite() && dx[1].is_finite() && dx[2].is_finite() {
                        // Safety step clamp to prevent catastrophic overshoot on extreme deformations
                        let step_len = norm3d(dx);
                        let dx_clamped = if step_len > 0.25 {
                            scale3d(dx, 0.25 / step_len)
                        } else {
                            dx
                        };
                        let cur = v3_from_f32(pos_ro[vi]);
                        let updated = v3_to_f32(add3d(cur, dx_clamped));
                        // SAFETY: vertices in the same color class are independent (no shared constraint).
                        unsafe {
                            pos_ptr.write(vi, updated);
                        }
                    }
                };

                if verts.len() >= 64 {
                    verts.par_iter().for_each(run_vertex);
                } else {
                    verts.iter().for_each(run_vertex);
                }
            }

            // Record (x_in, r = x_sweep - x_in) for Periodic Anderson Acceleration
            if paa_k > 0 {
                let mut x_snap = Vec::with_capacity(n_v);
                let mut r_snap = Vec::with_capacity(n_v);
                for i in 0..n_v {
                    let xi = v3_from_f32(x_before_sweep[i]);
                    let fi = v3_from_f32(pos[i]);
                    x_snap.push(xi);
                    r_snap.push(sub3d(fi, xi));
                }
                if paa_x_hist.len() > paa_m {
                    paa_x_hist.remove(0);
                    paa_r_hist.remove(0);
                }
                paa_x_hist.push(x_snap);
                paa_r_hist.push(r_snap);
            }

            // Periodic Anderson Acceleration mixing step every `paa_period_k` iterations,
            // safeguarded strictly by total incremental potential energy!
            let mut paa_accepted = false;
            if paa_k > 0 && (iter + 1).is_multiple_of(paa_k) && paa_r_hist.len() >= 2 {
                let hist_len = paa_r_hist.len();
                let m_k = (hist_len - 1).min(paa_m);
                let start = hist_len - 1 - m_k;
                let r_last = &paa_r_hist[hist_len - 1];
                let x_last = &paa_x_hist[hist_len - 1];

                // Build normal equations A_{ab} = dR_a . dR_b + tik * delta_{ab}, b_a = dR_a . r_last
                let mut a_mat = vec![vec![0.0_f64; m_k]; m_k];
                let mut b_vec = vec![0.0_f64; m_k];
                for a in 0..m_k {
                    let ra0 = &paa_r_hist[start + a];
                    let ra1 = &paa_r_hist[start + a + 1];
                    let mut ba = 0.0_f64;
                    for i in 0..n_v {
                        if inv_mass[i] > 0.0 {
                            let dra = sub3d(ra1[i], ra0[i]);
                            ba += dot3d(dra, r_last[i]);
                        }
                    }
                    b_vec[a] = ba;
                    for b in a..m_k {
                        let rb0 = &paa_r_hist[start + b];
                        let rb1 = &paa_r_hist[start + b + 1];
                        let mut sab = 0.0_f64;
                        for i in 0..n_v {
                            if inv_mass[i] > 0.0 {
                                let dra = sub3d(ra1[i], ra0[i]);
                                let drb = sub3d(rb1[i], rb0[i]);
                                sab += dot3d(dra, drb);
                            }
                        }
                        a_mat[a][b] = sab;
                        a_mat[b][a] = sab;
                    }
                }
                let trace: f64 = (0..m_k).map(|k| a_mat[k][k]).sum();
                let tik = 1e-7 * (trace / m_k as f64) + 1e-14;
                for (k, row) in a_mat.iter_mut().enumerate().take(m_k) {
                    row[k] += tik;
                }

                if let Some(gamma_aa) = solve_small_dense_f64(a_mat, b_vec) {
                    let mut all_finite = true;
                    for i in 0..n_v {
                        if inv_mass[i] <= 0.0 {
                            x_aa_cand[i] = pos[i];
                            continue;
                        }
                        let mut cand = add3d(x_last[i], r_last[i]);
                        for (a, &ga) in gamma_aa.iter().enumerate() {
                            let dx_a = sub3d(paa_x_hist[start + a + 1][i], paa_x_hist[start + a][i]);
                            let dr_a = sub3d(paa_r_hist[start + a + 1][i], paa_r_hist[start + a][i]);
                            cand = sub3d(cand, scale3d(add3d(dx_a, dr_a), ga));
                        }
                        if !cand[0].is_finite() || !cand[1].is_finite() || !cand[2].is_finite() {
                            all_finite = false;
                            break;
                        }
                        x_aa_cand[i] = v3_to_f32(cand);
                    }
                    if all_finite {
                        let e_cur = eval_total_incremental_energy(
                            pos,
                            prev_pos,
                            &inertia_y,
                            inv_mass,
                            tris,
                            bends,
                            seams,
                            buttons,
                            attaches,
                            pin_tacks,
                            body_verts,
                            body_tris,
                            avbd_state,
                            welded,
                            h,
                            mu,
                            params,
                            cfg,
                        );
                        let e_aa = eval_total_incremental_energy(
                            &x_aa_cand,
                            prev_pos,
                            &inertia_y,
                            inv_mass,
                            tris,
                            bends,
                            seams,
                            buttons,
                            attaches,
                            pin_tacks,
                            body_verts,
                            body_tris,
                            avbd_state,
                            welded,
                            h,
                            mu,
                            params,
                            cfg,
                        );
                        if e_aa.is_finite() && e_aa <= e_cur {
                            pos.copy_from_slice(&x_aa_cand);
                            paa_accepted = true;
                            // Reset Chebyshev momentum after an accepted AA jump
                            cheb_step = 0;
                            cheb_omega = 1.0;
                            x_prev_iter.copy_from_slice(pos);
                        }
                    }
                }
            }

            // Chebyshev relaxation between color sweeps (skipped on iteration where AA fired)
            if !paa_accepted {
                if cheb_rho > 0.0 && cheb_step >= 1 {
                    let rho2 = cheb_rho * cheb_rho;
                    cheb_omega = if cheb_step == 1 {
                        2.0 / (2.0 - rho2)
                    } else {
                        4.0 / (4.0 - rho2 * cheb_omega)
                    };
                    let omega_eff = cheb_omega.clamp(1.0, 1.85);
                    let mut cand_ok = true;
                    for i in 0..n_v {
                        if inv_mass[i] <= 0.0 {
                            x_aa_cand[i] = pos[i];
                            continue;
                        }
                        let p_cur = v3_from_f32(pos[i]);
                        let p_old = v3_from_f32(x_prev_iter[i]);
                        let p_cheb = add3d(p_old, scale3d(sub3d(p_cur, p_old), omega_eff));
                        if !p_cheb[0].is_finite() || !p_cheb[1].is_finite() || !p_cheb[2].is_finite()
                        {
                            cand_ok = false;
                            break;
                        }
                        x_aa_cand[i] = v3_to_f32(p_cheb);
                    }
                    if cand_ok {
                        let e_cur = eval_total_incremental_energy(
                            pos,
                            prev_pos,
                            &inertia_y,
                            inv_mass,
                            tris,
                            bends,
                            seams,
                            buttons,
                            attaches,
                            pin_tacks,
                            body_verts,
                            body_tris,
                            avbd_state,
                            welded,
                            h,
                            mu,
                            params,
                            cfg,
                        );
                        let e_cheb = eval_total_incremental_energy(
                            &x_aa_cand,
                            prev_pos,
                            &inertia_y,
                            inv_mass,
                            tris,
                            bends,
                            seams,
                            buttons,
                            attaches,
                            pin_tacks,
                            body_verts,
                            body_tris,
                            avbd_state,
                            welded,
                            h,
                            mu,
                            params,
                            cfg,
                        );
                        // Allow small Chebyshev oscillation (< 1.05x) while blocking divergence
                        if e_cheb.is_finite() && e_cheb <= e_cur * 1.05 + 1e-9 {
                            x_prev_iter.copy_from_slice(&x_before_sweep);
                            pos.copy_from_slice(&x_aa_cand);
                            cheb_step += 1;
                        } else {
                            x_prev_iter.copy_from_slice(pos);
                            cheb_step = 0;
                            cheb_omega = 1.0;
                        }
                    } else {
                        x_prev_iter.copy_from_slice(pos);
                        cheb_step = 0;
                        cheb_omega = 1.0;
                    }
                } else {
                    x_prev_iter.copy_from_slice(&x_before_sweep);
                    cheb_step += 1;
                }
            }

            // Update AVBD dual multipliers & adaptive penalties for next sweep
            update_avbd_duals(
                pos,
                inv_mass,
                seams,
                buttons,
                attaches,
                body_verts,
                body_tris,
                avbd_state,
                welded,
                h,
                params,
                cfg,
            );
        }

        // Solidify shape retention, solidify angle retention & bending plasticity
        apply_solidify_shape_retention(
            pos,
            solidify_rest_pos,
            inv_mass,
            triangles,
            tri_craft,
            panel_ids,
        );
        apply_solidify_angle_retention(bends, pos, panel_ids, panel_solidify_angle_strength);
        update_bend_plasticity(bends, pos);

        // Final safety non-penetration CCD + BVH projection for BarrierFreeCcd / BarrierFilteredThickness
        if params.enable_body_collision != 0
            && !body_tris.is_empty()
            && matches!(
                cfg.contact_mode,
                garment_ir::ContactBarrierMode::BarrierFreeCcd
                    | garment_ir::ContactBarrierMode::BarrierFilteredThickness
            )
        {
            enforce_post_sweep_ccd_body_safety(
                pos,
                prev_pos,
                inv_mass,
                coll_radius,
                body_verts,
                body_tris,
                body_bvh,
                params,
                cfg,
            );
        }

        // Validate finiteness and update velocities
        for i in 0..n_v {
            let p = pos[i];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(crate::SolverError::NonFinitePosition(i));
            }
            if inv_mass[i] > 0.0 {
                vel[i] = [
                    ((p[0] as f64 - prev_pos[i][0] as f64) * inv_h) as f32,
                    ((p[1] as f64 - prev_pos[i][1] as f64) * inv_h) as f32,
                    ((p[2] as f64 - prev_pos[i][2] as f64) * inv_h) as f32,
                ];
            } else {
                vel[i] = [0.0; 3];
            }
        }
    }

    // Compute final diagnostics
    let (max_strain, max_stress, stress_sum, stress_cnt, tight_cnt) = tris
        .par_iter()
        .map(|tc| {
            let x0 = v3_from_f32(pos[tc.v[0] as usize]);
            let x1 = v3_from_f32(pos[tc.v[1] as usize]);
            let x2 = v3_from_f32(pos[tc.v[2] as usize]);
            let (_, _, _, es, skpa) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, true);
            (es, skpa, skpa as f64, 1usize, usize::from(es > 0.08))
        })
        .reduce(
            || (0.0_f32, 0.0_f32, 0.0_f64, 0usize, 0usize),
            |a, b| (a.0.max(b.0), a.1.max(b.1), a.2 + b.2, a.3 + b.3, a.4 + b.4),
        );

    let max_seam_gap_m: f32 = seams
        .par_iter()
        .filter(|sc| sc.is_elastic == 0 && sc.is_taped == 0)
        .map(|sc| (norm(sub(pos[sc.v_a as usize], pos[sc.v_b as usize])) - sc.rest_len).abs())
        .reduce(|| 0.0_f32, f32::max);

    let (max_pen_mm, pen_verts) = measure_body_penetration(
        pos,
        inv_mass,
        coll_radius,
        body_verts,
        body_tris,
        body_bvh,
        params,
    );

    Ok(DiagnosticsPod {
        max_penetration_mm: max_pen_mm,
        penetrating_verts: pen_verts,
        max_seam_gap_mm: max_seam_gap_m * 1000.0,
        layer_inversions: self_intersections,
        max_strain_pct: max_strain * 100.0,
        mean_stress_kpa: if stress_cnt > 0 {
            (stress_sum / stress_cnt as f64) as f32
        } else {
            0.0
        },
        max_stress_kpa: max_stress,
        fit_tight_ratio: if stress_cnt > 0 {
            tight_cnt as f32 / stress_cnt as f32
        } else {
            0.0
        },
        contact_overflow_count: overflow_total,
        multipass_retries: 0,
        solve_time_ms: t0.elapsed().as_secs_f32() * 1000.0,
        active_backend,
        self_intersections,
        _pad: [0; 3],
    })
}
