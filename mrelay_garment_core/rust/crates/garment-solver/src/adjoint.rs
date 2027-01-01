//! Differentiable Implicit-Adjoint Sensitivity Layer for MRelay Garment Core v0.3.0.
//!
//! At converged quasi-static / substep equilibrium `g(x*, theta) = 0`, the implicit function
//! theorem yields:
//! ```text
//!   H_xx * w = grad_x L(x*),
//!   dL / dtheta = -w^T * (dg / dtheta)
//! ```
//! Solved with block-Jacobi-preconditioned Conjugate Gradient over the exact equilibrium
//! tangent operator `v -> H_xx v` (pins/regularization + StVK + Cubic I_5 + bending +
//! AVBD seams/buttons/attaches + active contacts).

use crate::GarmentSolver;
use crate::avbd::{
    attach_target_point, eval_bend_energy_grad_hess, eval_button_avbd_term, eval_seam_avbd_term,
    eval_tri_i5_energy_grad_hess, eval_tri_stvk_energy_grad_hess,
};
use crate::contact_v3::eval_contact_vertex_term;
use crate::math::{
    Mat3d, Vec3d, add3d, dot3d, inv_sym_3x3_f64, mat3_add, mat3_diag, mat3_mul_vec, mat3_zero,
    norm2_3d, project_sym_3x3_spd, scale3d, sub3d, v3_from_f32,
};
use garment_ir::{AdjointSensitivityReport, BendConstraintPod, StrainLimitModel};

/// Assemble the exact 12x12 local bending Hessian for a 4-vertex dihedral stencil
/// via high-precision central finite differences of the analytical gradient `g_bend` in `f64`,
/// capturing both Gauss-Newton and geometric curvature terms cleanly.
fn exact_bend_hessian_12x12(b: &BendConstraintPod, p: [Vec3d; 4]) -> [[Mat3d; 4]; 4] {
    let mut h = [[mat3_zero(); 4]; 4];
    let eps = 1e-6_f64;
    for beta in 0..4 {
        for axis in 0..3 {
            let mut p_plus = p;
            let mut p_minus = p;
            p_plus[beta][axis] += eps;
            p_minus[beta][axis] -= eps;
            let Some((_, gp, _)) =
                eval_bend_energy_grad_hess(b, p_plus[0], p_plus[1], p_plus[2], p_plus[3])
            else {
                return [[mat3_zero(); 4]; 4];
            };
            let Some((_, gm, _)) =
                eval_bend_energy_grad_hess(b, p_minus[0], p_minus[1], p_minus[2], p_minus[3])
            else {
                return [[mat3_zero(); 4]; 4];
            };
            let inv_2eps = 0.5 / eps;
            for alpha in 0..4 {
                for row in 0..3 {
                    h[alpha][beta][row][axis] = (gp[alpha][row] - gm[alpha][row]) * inv_2eps;
                }
            }
        }
    }
    // Symmetrize 12x12 block matrix
    for alpha in 0..4 {
        for beta in alpha..4 {
            for r in 0..3 {
                for c in 0..3 {
                    let avg = 0.5 * (h[alpha][beta][r][c] + h[beta][alpha][c][r]);
                    h[alpha][beta][r][c] = avg;
                    h[beta][alpha][c][r] = avg;
                }
            }
        }
    }
    h
}

/// Precomputed symmetric sparse block tangent representation of `H_xx` at equilibrium `x*`.
struct EquilibriumTangent {
    n_verts: usize,
    free_mask: Vec<bool>,
    /// Regularization / inertia floor per free vertex.
    reg_diag: f64,
    /// Per-triangle 3x3 blocks `([v0, v1, v2], H[3][3])`.
    tri_blocks: Vec<([usize; 3], [[Mat3d; 3]; 3])>,
    /// Per-bend 4x4 blocks `([v0, v1, v2, v3], H[4][4])`.
    bend_blocks: Vec<([usize; 4], [[Mat3d; 4]; 4])>,
    /// Per-pair (seam/button) blocks `(va, vb, H_aa, H_ab)`.
    pair_blocks: Vec<(usize, usize, Mat3d, Mat3d)>,
    /// Per-vertex extra diagonal blocks (attachments + active contacts).
    vert_diag: Vec<Mat3d>,
    /// Precomputed block-Jacobi preconditioner `D_ii^{-1}`.
    jacobi_inv: Vec<Mat3d>,
}

impl EquilibriumTangent {
    fn build(solver: &GarmentSolver) -> Self {
        let n_v = solver.pos.len();
        let free_mask: Vec<bool> = solver.inv_mass.iter().map(|&w| w > 0.0).collect();
        let any_pinned = free_mask.iter().any(|&f| !f);

        let cfg = &solver.config_v3;
        let params = &solver.params;
        let use_i5 = cfg.strain_model == StrainLimitModel::CubicInexactI5;
        let i5_w = cfg.i5_strain_weight as f64;
        let h_sub = (params.dt / params.substeps.max(1) as f32) as f64;
        let beta_default = cfg.avbd_beta_init as f64;

        let mut diag_acc = vec![mat3_zero(); n_v];
        let mut tri_blocks = Vec::with_capacity(solver.tri_constraints.items.len());
        let mut bend_blocks = Vec::with_capacity(solver.bend_constraints.items.len());
        let mut pair_blocks = Vec::new();
        let mut vert_diag = vec![mat3_zero(); n_v];

        // 1. StVK + Cubic I_5 triangles (exact analytical Hessian)
        for tc in &solver.tri_constraints.items {
            let idx = [tc.v[0] as usize, tc.v[1] as usize, tc.v[2] as usize];
            if idx[0] == idx[1] || idx[1] == idx[2] || idx[2] == idx[0] {
                continue;
            }
            let x0 = v3_from_f32(solver.pos[idx[0]]);
            let x1 = v3_from_f32(solver.pos[idx[1]]);
            let x2 = v3_from_f32(solver.pos[idx[2]]);
            let (_, _, mut h_blk, _, _) = eval_tri_stvk_energy_grad_hess(tc, x0, x1, x2, false);
            if use_i5 {
                let (_, _, h_i5) = eval_tri_i5_energy_grad_hess(tc, x0, x1, x2, i5_w);
                for a in 0..3 {
                    for b in 0..3 {
                        h_blk[a][b] = mat3_add(h_blk[a][b], h_i5[a][b]);
                    }
                }
            }
            for k in 0..3 {
                diag_acc[idx[k]] = mat3_add(diag_acc[idx[k]], h_blk[k][k]);
            }
            tri_blocks.push((idx, h_blk));
        }

        // 2. Exact dihedral bending Hessian
        for bc in &solver.bend_constraints.items {
            if bc.bend_stiff <= 1e-12 {
                continue;
            }
            let idx = [
                bc.v[0] as usize,
                bc.v[1] as usize,
                bc.v[2] as usize,
                bc.v[3] as usize,
            ];
            let p = [
                v3_from_f32(solver.pos[idx[0]]),
                v3_from_f32(solver.pos[idx[1]]),
                v3_from_f32(solver.pos[idx[2]]),
                v3_from_f32(solver.pos[idx[3]]),
            ];
            let h_b = exact_bend_hessian_12x12(bc, p);
            for k in 0..4 {
                diag_acc[idx[k]] = mat3_add(diag_acc[idx[k]], h_b[k][k]);
            }
            bend_blocks.push((idx, h_b));
        }

        // 3. AVBD seams
        for (si, sc) in solver.seam_constraints.items.iter().enumerate() {
            let (dual, beta) = solver
                .avbd_state
                .seam_duals
                .get(si)
                .copied()
                .unwrap_or(([0.0; 3], beta_default));
            let va = sc.v_a as usize;
            let vb = sc.v_b as usize;
            let (_, _, _, h_aa, h_ab) = eval_seam_avbd_term(
                sc,
                v3_from_f32(solver.pos[va]),
                v3_from_f32(solver.pos[vb]),
                dual,
                beta,
                solver.welded,
            );
            diag_acc[va] = mat3_add(diag_acc[va], h_aa);
            diag_acc[vb] = mat3_add(diag_acc[vb], h_aa);
            pair_blocks.push((va, vb, h_aa, h_ab));
        }

        // 4. AVBD buttons
        for (bi, btn) in solver.button_constraints.iter().enumerate() {
            let (dual, beta) = solver
                .avbd_state
                .button_duals
                .get(bi)
                .copied()
                .unwrap_or((0.0, beta_default));
            let va = btn.v_button as usize;
            let vb = btn.v_hole as usize;
            let (_, _, _, h_aa, h_ab) = eval_button_avbd_term(
                btn,
                v3_from_f32(solver.pos[va]),
                v3_from_f32(solver.pos[vb]),
                dual,
                beta,
            );
            diag_acc[va] = mat3_add(diag_acc[va], h_aa);
            diag_acc[vb] = mat3_add(diag_acc[vb], h_aa);
            pair_blocks.push((va, vb, h_aa, h_ab));
        }

        // 5. Body attachments
        for (ai, ac) in solver.attach_constraints.iter().enumerate() {
            let vi = ac.cloth_v as usize;
            if vi < n_v
                && attach_target_point(ac, solver.pos[vi], &solver.body_verts, &solver.body_tris)
                    .is_some()
            {
                let (_, beta) = solver
                    .avbd_state
                    .attach_duals
                    .get(ai)
                    .copied()
                    .unwrap_or(([0.0; 3], beta_default));
                let k_eff = beta * (ac.stiffness.clamp(0.01, 1.0) as f64);
                let h_v = mat3_diag(k_eff);
                vert_diag[vi] = mat3_add(vert_diag[vi], h_v);
                diag_acc[vi] = mat3_add(diag_acc[vi], h_v);
            }
        }

        // 6. Active contacts (normal contact Hessian; static equilibrium has zero friction velocity)
        for c in &solver.avbd_state.contact_state.active_contacts {
            let vi = c.cloth_v;
            if vi < n_v && free_mask[vi] {
                let m_i = 1.0 / (solver.inv_mass[vi] as f64);
                let (_, _, h_c) = eval_contact_vertex_term(
                    c,
                    v3_from_f32(solver.pos[vi]),
                    v3_from_f32(solver.pos[vi]),
                    m_i,
                    h_sub,
                    0.0,
                    params,
                    cfg,
                    false,
                );
                vert_diag[vi] = mat3_add(vert_diag[vi], h_c);
                diag_acc[vi] = mat3_add(diag_acc[vi], h_c);
            }
        }

        // Tiny Tikhonov regularization for soft out-of-plane modes (or inertia fallback if unpinned)
        let reg_diag = if any_pinned {
            1e-6
        } else {
            let avg_m = solver
                .inv_mass
                .iter()
                .filter(|&&w| w > 0.0)
                .map(|&w| 1.0 / w as f64)
                .sum::<f64>()
                / (n_v.max(1) as f64);
            (avg_m / (h_sub * h_sub).max(1e-12)).max(1e-4)
        };

        let mut jacobi_inv = vec![mat3_zero(); n_v];
        for i in 0..n_v {
            if free_mask[i] {
                let d_ii = mat3_add(diag_acc[i], mat3_diag(reg_diag));
                let d_spd = project_sym_3x3_spd(d_ii, reg_diag.max(1e-8));
                jacobi_inv[i] = inv_sym_3x3_f64(d_spd).unwrap_or_else(|| mat3_diag(1.0));
            }
        }

        Self {
            n_verts: n_v,
            free_mask,
            reg_diag,
            tri_blocks,
            bend_blocks,
            pair_blocks,
            vert_diag,
            jacobi_inv,
        }
    }

    /// Matrix-vector product `y = H_xx * v` restricted to the free-vertex subspace.
    fn matvec(&self, v: &[Vec3d], out: &mut [Vec3d]) {
        for i in 0..self.n_verts {
            if self.free_mask[i] {
                let vi = v[i];
                let d_v = mat3_mul_vec(self.vert_diag[i], vi);
                out[i] = add3d(d_v, scale3d(vi, self.reg_diag));
            } else {
                out[i] = [0.0; 3];
            }
        }

        for &(idx, h_blk) in &self.tri_blocks {
            for a in 0..3 {
                let ia = idx[a];
                if !self.free_mask[ia] {
                    continue;
                }
                let mut acc = [0.0; 3];
                for b in 0..3 {
                    let ib = idx[b];
                    if self.free_mask[ib] {
                        acc = add3d(acc, mat3_mul_vec(h_blk[a][b], v[ib]));
                    }
                }
                out[ia] = add3d(out[ia], acc);
            }
        }

        for &(idx, h_blk) in &self.bend_blocks {
            for a in 0..4 {
                let ia = idx[a];
                if !self.free_mask[ia] {
                    continue;
                }
                let mut acc = [0.0; 3];
                for b in 0..4 {
                    let ib = idx[b];
                    if self.free_mask[ib] {
                        acc = add3d(acc, mat3_mul_vec(h_blk[a][b], v[ib]));
                    }
                }
                out[ia] = add3d(out[ia], acc);
            }
        }

        for &(va, vb, h_aa, h_ab) in &self.pair_blocks {
            if self.free_mask[va] {
                let mut acc = mat3_mul_vec(h_aa, v[va]);
                if self.free_mask[vb] {
                    acc = add3d(acc, mat3_mul_vec(h_ab, v[vb]));
                }
                out[va] = add3d(out[va], acc);
            }
            if self.free_mask[vb] {
                let mut acc = mat3_mul_vec(h_aa, v[vb]);
                if self.free_mask[va] {
                    acc = add3d(acc, mat3_mul_vec(h_ab, v[va]));
                }
                out[vb] = add3d(out[vb], acc);
            }
        }
    }

    /// Block-Jacobi preconditioned Conjugate Gradient solve for `H_xx * w = rhs`.
    /// Returns `(w, iterations, relative_residual)`.
    fn solve_pcg(&self, rhs: &[Vec3d], max_iters: usize, tol: f64) -> (Vec<Vec3d>, u32, f64) {
        let n = self.n_verts;
        let mut w = vec![[0.0_f64; 3]; n];
        let mut r = vec![[0.0_f64; 3]; n];
        let mut rhs_norm2 = 0.0_f64;
        for i in 0..n {
            if self.free_mask[i] {
                r[i] = rhs[i];
                rhs_norm2 += norm2_3d(rhs[i]);
            }
        }
        let rhs_norm = rhs_norm2.sqrt();
        if rhs_norm < 1e-18 {
            return (w, 0, 0.0);
        }

        let mut z = vec![[0.0_f64; 3]; n];
        let mut p = vec![[0.0_f64; 3]; n];
        let mut ap = vec![[0.0_f64; 3]; n];

        let mut rz_old = 0.0_f64;
        for i in 0..n {
            if self.free_mask[i] {
                z[i] = mat3_mul_vec(self.jacobi_inv[i], r[i]);
                p[i] = z[i];
                rz_old += dot3d(r[i], z[i]);
            }
        }

        let mut iters_done = 0u32;
        let mut rel_res = 1.0_f64;

        for iter in 0..max_iters.max(1) {
            iters_done = (iter + 1) as u32;
            self.matvec(&p, &mut ap);
            let mut pap = 0.0_f64;
            for i in 0..n {
                if self.free_mask[i] {
                    pap += dot3d(p[i], ap[i]);
                }
            }
            if !pap.is_finite() || pap <= 1e-24 {
                break;
            }
            let alpha = rz_old / pap;
            let mut r_norm2 = 0.0_f64;
            for i in 0..n {
                if self.free_mask[i] {
                    w[i] = add3d(w[i], scale3d(p[i], alpha));
                    r[i] = sub3d(r[i], scale3d(ap[i], alpha));
                    r_norm2 += norm2_3d(r[i]);
                }
            }
            rel_res = r_norm2.sqrt() / rhs_norm;
            if rel_res <= tol {
                break;
            }
            let mut rz_new = 0.0_f64;
            for i in 0..n {
                if self.free_mask[i] {
                    z[i] = mat3_mul_vec(self.jacobi_inv[i], r[i]);
                    rz_new += dot3d(r[i], z[i]);
                }
            }
            if rz_old.abs() < 1e-30 {
                break;
            }
            let beta = rz_new / rz_old;
            for i in 0..n {
                if self.free_mask[i] {
                    p[i] = add3d(z[i], scale3d(p[i], beta));
                }
            }
            rz_old = rz_new;
        }

        (w, iters_done, rel_res)
    }
}

/// Compute differentiable implicit-adjoint parameter sensitivities of
/// `L(x) = 0.5 * sum_i w_i * ||x_i - x_i^target||^2` with respect to fabric stiffness,
/// areal density (GSM), and 2D pattern U/V scale factors.
pub fn compute_adjoint_sensitivity(
    solver: &GarmentSolver,
    target_positions: &[[f32; 3]],
    vertex_weights: &[f32],
    cg_max_iters: usize,
    cg_tol: f64,
) -> AdjointSensitivityReport {
    let n_v = solver.pos.len();
    if n_v == 0 || target_positions.len() != n_v {
        return AdjointSensitivityReport::default();
    }

    // 1. Loss L(x) and gradient grad_x L
    let mut loss = 0.0_f64;
    let mut grad_loss = vec![[0.0_f64; 3]; n_v];
    for i in 0..n_v {
        let wi = vertex_weights.get(i).copied().unwrap_or(1.0) as f64;
        let diff = sub3d(v3_from_f32(solver.pos[i]), v3_from_f32(target_positions[i]));
        loss += 0.5 * wi * norm2_3d(diff);
        if solver.inv_mass[i] > 0.0 {
            grad_loss[i] = scale3d(diff, wi);
        }
    }

    // 2. Assemble exact equilibrium tangent H_xx and solve H_xx * w = grad_x L via block-Jacobi PCG
    let tangent = EquilibriumTangent::build(solver);
    let (w_adj, cg_iters, cg_res) = tangent.solve_pcg(&grad_loss, cg_max_iters, cg_tol);

    // 3. Accumulate exact `-w^T * (dg / dtheta)` for all 7 parameters
    let mut d_stretch_warp = 0.0_f64;
    let mut d_stretch_weft = 0.0_f64;
    let mut d_bend_warp = 0.0_f64;
    let mut d_bend_weft = 0.0_f64;
    let mut d_density_gsm = 0.0_f64;
    let mut d_pattern_scale_u = 0.0_f64;
    let mut d_pattern_scale_v = 0.0_f64;

    let use_i5 = solver.config_v3.strain_model == StrainLimitModel::CubicInexactI5;
    let i5_w = solver.config_v3.i5_strain_weight as f64;
    let grav = if solver.params.weld_stage == 0 {
        [0.0_f64; 3]
    } else {
        v3_from_f32(solver.params.gravity)
    };

    // Track per-vertex tributary area sum(a_t / 3) for density_gsm and pattern_scale mass terms
    let mut vert_area_share = vec![0.0_f64; n_v];

    // 3a. StVK + Cubic I_5 sensitivities (stretch_warp, stretch_weft, pattern_scale_u, pattern_scale_v)
    for tc in &solver.tri_constraints.items {
        let idx = [tc.v[0] as usize, tc.v[1] as usize, tc.v[2] as usize];
        if idx[0] == idx[1] || idx[1] == idx[2] || idx[2] == idx[0] {
            continue;
        }
        let a = tc.rest_area as f64;
        if a <= 1e-12 {
            continue;
        }
        for &vi in &idx {
            vert_area_share[vi] += a / 3.0;
        }

        let d00 = tc.dm_inv[0] as f64;
        let d10 = tc.dm_inv[1] as f64;
        let d01 = tc.dm_inv[2] as f64;
        let d11 = tc.dm_inv[3] as f64;
        let bu = [-(d00 + d10), d00, d10];
        let bv = [-(d01 + d11), d01, d11];

        let x0 = v3_from_f32(solver.pos[idx[0]]);
        let x1 = v3_from_f32(solver.pos[idx[1]]);
        let x2 = v3_from_f32(solver.pos[idx[2]]);
        let e1 = sub3d(x1, x0);
        let e2 = sub3d(x2, x0);
        let f_u = add3d(scale3d(e1, d00), scale3d(e2, d10));
        let f_v = add3d(scale3d(e1, d01), scale3d(e2, d11));

        let e_uu = 0.5 * (dot3d(f_u, f_u) - 1.0);
        let e_vv = 0.5 * (dot3d(f_v, f_v) - 1.0);
        let gamma_uv = dot3d(f_u, f_v);

        let comp = (tc.comp_ratio as f64).max(1e-4);
        let dku_dkw = if e_uu < 0.0 { comp } else { 1.0 };
        let dkv_dkf = if e_vv < 0.0 { comp } else { 1.0 };
        let ku = (tc.stretch_warp as f64 * dku_dkw).max(1e-3);
        let kv = (tc.stretch_weft as f64 * dkv_dkf).max(1e-3);
        let ks = (tc.shear as f64).max(1e-3);
        let nu = (tc.poisson as f64).clamp(0.0, 0.48);
        let c_nu = 1.0 / (1.0 - nu * nu);
        let sqrt_kukv = (ku * kv).sqrt();
        let k_uv = nu * sqrt_kukv;

        let s_uu = c_nu * (ku * e_uu + k_uv * e_vv);
        let s_vv = c_nu * (k_uv * e_uu + kv * e_vv);
        let s_uv = ks * gamma_uv;

        let p_u = add3d(scale3d(f_u, s_uu), scale3d(f_v, s_uv));
        let p_v = add3d(scale3d(f_u, s_uv), scale3d(f_v, s_vv));

        // d_stretch_warp
        let dkuv_dkw = nu * 0.5 * (kv / ku).sqrt() * dku_dkw;
        let dsuu_dkw = c_nu * (dku_dkw * e_uu + dkuv_dkw * e_vv);
        let dsvv_dkw = c_nu * (dkuv_dkw * e_uu);
        let dpu_dkw = scale3d(f_u, dsuu_dkw);
        let dpv_dkw = scale3d(f_v, dsvv_dkw);

        // d_stretch_weft
        let dkuv_dkf = nu * 0.5 * (ku / kv).sqrt() * dkv_dkf;
        let dsuu_dkf = c_nu * (dkuv_dkf * e_vv);
        let dsvv_dkf = c_nu * (dkuv_dkf * e_uu + dkv_dkf * e_vv);
        let dpu_dkf = scale3d(f_u, dsuu_dkf);
        let dpv_dkf = scale3d(f_v, dsvv_dkf);

        // d_pattern_scale_u (at s_u = 1: a -> s_u*a, bu -> bu/s_u, f_u -> f_u/s_u)
        let dot_euu_su = -dot3d(f_u, f_u);
        let dot_gam_su = -gamma_uv;
        let dot_suu_su = c_nu * ku * dot_euu_su;
        let dot_svv_su = c_nu * k_uv * dot_euu_su;
        let dot_suv_su = ks * dot_gam_su;
        let dot_pu_su = add3d(
            add3d(scale3d(f_u, dot_suu_su - s_uu), scale3d(f_v, dot_suv_su)),
            [0.0; 3],
        );
        let dot_pv_su = add3d(scale3d(f_u, dot_suv_su - s_uv), scale3d(f_v, dot_svv_su));
        let pv_eff_su = add3d(p_v, dot_pv_su);

        // d_pattern_scale_v (at s_v = 1: a -> s_v*a, bv -> bv/s_v, f_v -> f_v/s_v)
        let dot_evv_sv = -dot3d(f_v, f_v);
        let dot_gam_sv = -gamma_uv;
        let dot_suu_sv = c_nu * k_uv * dot_evv_sv;
        let dot_svv_sv = c_nu * kv * dot_evv_sv;
        let dot_suv_sv = ks * dot_gam_sv;
        let dot_pu_sv = add3d(scale3d(f_u, dot_suu_sv), scale3d(f_v, dot_suv_sv - s_uv));
        let dot_pv_sv = add3d(scale3d(f_u, dot_suv_sv), scale3d(f_v, dot_svv_sv - s_vv));
        let pu_eff_sv = add3d(p_u, dot_pu_sv);

        // Optional Cubic I_5 strain-limiting contribution to pattern_scale_u / pattern_scale_v
        let mut i5_du = [[0.0_f64; 3]; 3];
        let mut i5_dv = [[0.0_f64; 3]; 3];
        if use_i5 && i5_w > 0.0 {
            let su_len = f_u[0].hypot(f_u[1].hypot(f_u[2]));
            let sv_len = f_v[0].hypot(f_v[1].hypot(f_v[2]));
            let smax_u = 1.0 + (tc.strain_limit_u as f64).max(1e-4);
            let smax_v = 1.0 + (tc.strain_limit_v as f64).max(1e-4);
            if su_len > smax_u && su_len > 1e-10 {
                let delta = su_len - smax_u;
                let f_hat = scale3d(f_u, 1.0 / su_len);
                let g_u_base = scale3d(f_hat, 3.0 * i5_w * a * delta * delta);
                let dg_u_dsu = scale3d(f_hat, -6.0 * i5_w * a * delta * su_len);
                for alpha in 0..3 {
                    i5_du[alpha] = add3d(i5_du[alpha], scale3d(dg_u_dsu, bu[alpha]));
                    i5_dv[alpha] = add3d(i5_dv[alpha], scale3d(g_u_base, bu[alpha]));
                }
            }
            if sv_len > smax_v && sv_len > 1e-10 {
                let delta = sv_len - smax_v;
                let f_hat = scale3d(f_v, 1.0 / sv_len);
                let g_v_base = scale3d(f_hat, 3.0 * i5_w * a * delta * delta);
                let dg_v_dsv = scale3d(f_hat, -6.0 * i5_w * a * delta * sv_len);
                for alpha in 0..3 {
                    i5_du[alpha] = add3d(i5_du[alpha], scale3d(g_v_base, bv[alpha]));
                    i5_dv[alpha] = add3d(i5_dv[alpha], scale3d(dg_v_dsv, bv[alpha]));
                }
            }
        }

        for alpha in 0..3 {
            let wa = w_adj[idx[alpha]];
            if !tangent.free_mask[idx[alpha]] {
                continue;
            }
            let dg_kw = scale3d(
                add3d(scale3d(dpu_dkw, bu[alpha]), scale3d(dpv_dkw, bv[alpha])),
                a,
            );
            let dg_kf = scale3d(
                add3d(scale3d(dpu_dkf, bu[alpha]), scale3d(dpv_dkf, bv[alpha])),
                a,
            );
            let dg_su = add3d(
                scale3d(
                    add3d(scale3d(dot_pu_su, bu[alpha]), scale3d(pv_eff_su, bv[alpha])),
                    a,
                ),
                i5_du[alpha],
            );
            let dg_sv = add3d(
                scale3d(
                    add3d(scale3d(pu_eff_sv, bu[alpha]), scale3d(dot_pv_sv, bv[alpha])),
                    a,
                ),
                i5_dv[alpha],
            );

            d_stretch_warp -= dot3d(wa, dg_kw);
            d_stretch_weft -= dot3d(wa, dg_kf);
            d_pattern_scale_u -= dot3d(wa, dg_su);
            d_pattern_scale_v -= dot3d(wa, dg_sv);
        }
    }

    // 3b. Bending sensitivities (`bend_warp`, `bend_weft`)
    for bc in &solver.bend_constraints.items {
        if bc.bend_stiff <= 1e-12 {
            continue;
        }
        let idx = [
            bc.v[0] as usize,
            bc.v[1] as usize,
            bc.v[2] as usize,
            bc.v[3] as usize,
        ];
        let Some((_, gb, _)) = eval_bend_energy_grad_hess(
            bc,
            v3_from_f32(solver.pos[idx[0]]),
            v3_from_f32(solver.pos[idx[1]]),
            v3_from_f32(solver.pos[idx[2]]),
            v3_from_f32(solver.pos[idx[3]]),
        ) else {
            continue;
        };

        // Reconstruct warp/weft projection weights along edge `(v0, v1)` using rest UVs
        let u0 = solver.uv[idx[0]];
        let u1 = solver.uv[idx[1]];
        let pid = solver.panel_ids[idx[0]] as usize;
        let grain_rad = solver.panel_grain_rad.get(pid).copied().unwrap_or(0.0);
        let (sg, cg) = grain_rad.sin_cos();
        let du = u1[0] - u0[0];
        let dv = u1[1] - u0[1];
        let gu = du * cg + dv * sg;
        let gv = -du * sg + dv * cg;
        let len = gu.hypot(gv).max(1e-8);
        let cos2 = ((gv / len) * (gv / len)) as f64;
        let sin2 = 1.0 - cos2;
        let inv_k = 1.0 / (bc.bend_stiff as f64);

        let mut wg_over_k = 0.0_f64;
        for alpha in 0..4 {
            if tangent.free_mask[idx[alpha]] {
                wg_over_k += dot3d(w_adj[idx[alpha]], gb[alpha]) * inv_k;
            }
        }
        d_bend_warp -= wg_over_k * cos2;
        d_bend_weft -= wg_over_k * sin2;
    }

    // 3c. Density (GSM) and area-proportional mass term for `pattern_scale_u` / `pattern_scale_v`
    for i in 0..n_v {
        if !tangent.free_mask[i] {
            continue;
        }
        // dm_i / d(density_gsm) = 1e-3 * sum(a_t / 3)
        let dm_dgsm = 1e-3 * vert_area_share[i];
        // dg_i / d(density_gsm) = -dm_dgsm * grav
        let dg_gsm = scale3d(grav, -dm_dgsm);
        d_density_gsm -= dot3d(w_adj[i], dg_gsm);

        // Pattern scaling along u or v also scales rest_area -> tributary cloth mass scales by s_u, s_v
        let pid = solver.panel_ids[i] as usize;
        let rho_kg_m2 = (solver.panel_density_gsm.get(pid).copied().unwrap_or(160.0) as f64) * 1e-3;
        let m_tri_i = vert_area_share[i] * rho_kg_m2;
        let dg_mass_scale = scale3d(grav, -m_tri_i);
        let contrib = -dot3d(w_adj[i], dg_mass_scale);
        d_pattern_scale_u += contrib;
        d_pattern_scale_v += contrib;
    }

    AdjointSensitivityReport {
        loss,
        d_loss_d_stretch_warp: d_stretch_warp,
        d_loss_d_stretch_weft: d_stretch_weft,
        d_loss_d_bend_warp: d_bend_warp,
        d_loss_d_bend_weft: d_bend_weft,
        d_loss_d_density_gsm: d_density_gsm,
        d_loss_d_pattern_scale_u: d_pattern_scale_u,
        d_loss_d_pattern_scale_v: d_pattern_scale_v,
        adjoint_cg_iters: cg_iters,
        adjoint_residual: cg_res,
    }
}
