use crate::lbvh::{
    Aabb, MortonLbvh, closest_point_on_triangle, closest_points_segments, segment_triangle_ccd_toi,
};
use crate::math::{add, cross, dot, norm, norm2, scale, solve_sym_3x3, sub};
use garment_ir::{
    AttachConstraintPod, BendConstraintPod, ButtonConstraintPod, PressureZoneSpec,
    SeamConstraintPod, SolverParamsPod, TriCraftPod, TriStvkConstraintPod,
};
use rayon::prelude::*;

/// Exact coupled 3x3 Orthotropic StVK membrane XPBD projection (DiffXPBD / Voigt Green-Lagrange strain).
/// Computes deformation gradient `F = [f_u, f_v]`, Voigt Green strain `c = [E_uu, E_vv, gamma_uv]`,
/// compressive stiffness drop, strain limiting, and exact coupled XPBD position update.
/// Returns `(max_principal_strain, von_mises_stress_kpa)` for MD Stress/Strain/Fit diagnostics.
pub fn project_tri_stvk(
    c: &TriStvkConstraintPod,
    pos: &mut [[f32; 3]],
    inv_mass: &[f32],
    dt: f32,
) -> (f32, f32) {
    let i0 = c.v[0] as usize;
    let i1 = c.v[1] as usize;
    let i2 = c.v[2] as usize;
    let w0 = inv_mass[i0];
    let w1 = inv_mass[i1];
    let w2 = inv_mass[i2];
    if i0 == i1 || i1 == i2 || i2 == i0 || w0 + w1 + w2 <= 0.0 || c.rest_area <= 1e-12 {
        return (0.0, 0.0);
    }
    let (dx0, dx1, dx2, max_eng_strain, vm_kpa) =
        compute_tri_stvk_deltas(c, pos[i0], pos[i1], pos[i2], w0, w1, w2, dt);
    pos[i0] = add(pos[i0], dx0);
    pos[i1] = add(pos[i1], dx1);
    pos[i2] = add(pos[i2], dx2);
    (max_eng_strain, vm_kpa)
}

/// Pure delta computation for Orthotropic StVK membrane XPBD so both conflict-free parallel
/// Gauss-Seidel and parallel Jacobi passes share identical math.
#[allow(clippy::too_many_arguments)]
pub fn compute_tri_stvk_deltas(
    c: &TriStvkConstraintPod,
    x0: [f32; 3],
    x1: [f32; 3],
    x2: [f32; 3],
    w0: f32,
    w1: f32,
    w2: f32,
    dt: f32,
) -> ([f32; 3], [f32; 3], [f32; 3], f32, f32) {
    if w0 + w1 + w2 <= 0.0 || c.rest_area <= 1e-12 {
        return ([0.0; 3], [0.0; 3], [0.0; 3], 0.0, 0.0);
    }
    let e1 = sub(x1, x0);
    let e2 = sub(x2, x0);

    let d00 = c.dm_inv[0];
    let d10 = c.dm_inv[1];
    let d01 = c.dm_inv[2];
    let d11 = c.dm_inv[3];

    let f_u = add(scale(e1, d00), scale(e2, d10));
    let f_v = add(scale(e1, d01), scale(e2, d11));

    let e_uu = 0.5 * (dot(f_u, f_u) - 1.0);
    let e_vv = 0.5 * (dot(f_v, f_v) - 1.0);
    let gamma_uv = dot(f_u, f_v);

    let ku = if e_uu < 0.0 {
        (c.stretch_warp * c.comp_ratio).max(1e-3)
    } else {
        c.stretch_warp
    };
    let kv = if e_vv < 0.0 {
        (c.stretch_weft * c.comp_ratio).max(1e-3)
    } else {
        c.stretch_weft
    };
    let ks = c.shear.max(1e-3);
    let nu = c.poisson.clamp(0.0, 0.48);

    let sqrt_kukv = (ku * kv).sqrt();
    let inv_area_dt2 = 1.0 / (c.rest_area * dt * dt).max(1e-12);
    let alpha00 = inv_area_dt2 / ku;
    let alpha11 = inv_area_dt2 / kv;
    let alpha01 = -inv_area_dt2 * (nu / sqrt_kukv);
    let alpha22 = inv_area_dt2 / ks;

    let b0_u = -(d00 + d10);
    let b1_u = d00;
    let b2_u = d10;
    let b0_v = -(d01 + d11);
    let b1_v = d01;
    let b2_v = d11;

    let g_u0 = scale(f_u, b0_u);
    let g_u1 = scale(f_u, b1_u);
    let g_u2 = scale(f_u, b2_u);

    let g_v0 = scale(f_v, b0_v);
    let g_v1 = scale(f_v, b1_v);
    let g_v2 = scale(f_v, b2_v);

    let g_s0 = add(scale(f_u, b0_v), scale(f_v, b0_u));
    let g_s1 = add(scale(f_u, b1_v), scale(f_v, b1_u));
    let g_s2 = add(scale(f_u, b2_v), scale(f_v, b2_u));

    let j_m_jt = |a0: [f32; 3], a1: [f32; 3], a2: [f32; 3], d0: [f32; 3], d1: [f32; 3], d2: [f32; 3]| -> f32 {
        w0 * dot(a0, d0) + w1 * dot(a1, d1) + w2 * dot(a2, d2)
    };

    let m00 = j_m_jt(g_u0, g_u1, g_u2, g_u0, g_u1, g_u2) + alpha00;
    let m01 = j_m_jt(g_u0, g_u1, g_u2, g_v0, g_v1, g_v2) + alpha01;
    let m02 = j_m_jt(g_u0, g_u1, g_u2, g_s0, g_s1, g_s2);
    let m11 = j_m_jt(g_v0, g_v1, g_v2, g_v0, g_v1, g_v2) + alpha11;
    let m12 = j_m_jt(g_v0, g_v1, g_v2, g_s0, g_s1, g_s2);
    let m22 = j_m_jt(g_s0, g_s1, g_s2, g_s0, g_s1, g_s2) + alpha22;

    let mut dx0 = [0.0_f32; 3];
    let mut dx1 = [0.0_f32; 3];
    let mut dx2 = [0.0_f32; 3];

    if let Some(dlam) = solve_sym_3x3(
        [[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]],
        [-e_uu, -e_vv, -gamma_uv],
    ) {
        dx0 = scale(
            add(add(scale(g_u0, dlam[0]), scale(g_v0, dlam[1])), scale(g_s0, dlam[2])),
            w0,
        );
        dx1 = scale(
            add(add(scale(g_u1, dlam[0]), scale(g_v1, dlam[1])), scale(g_s1, dlam[2])),
            w1,
        );
        dx2 = scale(
            add(add(scale(g_u2, dlam[0]), scale(g_v2, dlam[1])), scale(g_s2, dlam[2])),
            w2,
        );
    }

    // Evaluate strain limit sequentially on the post-StVK positions to avoid
    // double-projecting large shrinkage / steam rest-metric updates.
    let nx0 = add(x0, dx0);
    let nx1 = add(x1, dx1);
    let nx2 = add(x2, dx2);
    let ne1 = sub(nx1, nx0);
    let ne2 = sub(nx2, nx0);
    let f_u_post = add(scale(ne1, d00), scale(ne2, d10));
    let f_v_post = add(scale(ne1, d01), scale(ne2, d11));
    let stretch_u = norm(f_u_post);
    let stretch_v = norm(f_v_post);
    let max_u = 1.0 + c.strain_limit_u;
    let max_v = 1.0 + c.strain_limit_v;
    if stretch_u > max_u {
        let gu0 = scale(f_u_post, b0_u);
        let gu1 = scale(f_u_post, b1_u);
        let gu2 = scale(f_u_post, b2_u);
        let c_lim = 0.5 * (stretch_u * stretch_u - max_u * max_u);
        let denom = j_m_jt(gu0, gu1, gu2, gu0, gu1, gu2) + 1e-9;
        let dl = -c_lim / denom;
        dx0 = add(dx0, scale(gu0, w0 * dl));
        dx1 = add(dx1, scale(gu1, w1 * dl));
        dx2 = add(dx2, scale(gu2, w2 * dl));
    }
    if stretch_v > max_v {
        let gv0 = scale(f_v_post, b0_v);
        let gv1 = scale(f_v_post, b1_v);
        let gv2 = scale(f_v_post, b2_v);
        let c_lim = 0.5 * (stretch_v * stretch_v - max_v * max_v);
        let denom = j_m_jt(gv0, gv1, gv2, gv0, gv1, gv2) + 1e-9;
        let dl = -c_lim / denom;
        dx0 = add(dx0, scale(gv0, w0 * dl));
        dx1 = add(dx1, scale(gv1, w1 * dl));
        dx2 = add(dx2, scale(gv2, w2 * dl));
    }

    let inv_1mnu2 = 1.0 / (1.0 - nu * nu).max(0.1);
    let s_uu = inv_1mnu2 * (ku * e_uu + nu * sqrt_kukv * e_vv);
    let s_vv = inv_1mnu2 * (nu * sqrt_kukv * e_uu + kv * e_vv);
    let s_uv = ks * gamma_uv;
    let vm_kpa = (s_uu * s_uu - s_uu * s_vv + s_vv * s_vv + 3.0 * s_uv * s_uv)
        .max(0.0)
        .sqrt();
    let max_eng_strain = (stretch_u - 1.0).abs().max((stretch_v - 1.0).abs());
    (dx0, dx1, dx2, max_eng_strain, vm_kpa)
}

/// Evaluate exact continuum Orthotropic StVK internal nodal forces (used for analytical
/// invariance & uniaxial/45-deg modulus verification without time-step integration artifacts).
pub fn eval_tri_stvk_forces(c: &TriStvkConstraintPod, pos: &[[f32; 3]]) -> [[f32; 3]; 3] {
    let x0 = pos[c.v[0] as usize];
    let x1 = pos[c.v[1] as usize];
    let x2 = pos[c.v[2] as usize];
    let e1 = sub(x1, x0);
    let e2 = sub(x2, x0);
    let [d00, d10, d01, d11] = c.dm_inv;

    let f_u = add(scale(e1, d00), scale(e2, d10));
    let f_v = add(scale(e1, d01), scale(e2, d11));

    let e_uu = 0.5 * (dot(f_u, f_u) - 1.0);
    let e_vv = 0.5 * (dot(f_v, f_v) - 1.0);
    let gamma_uv = dot(f_u, f_v);

    let ku = if e_uu < 0.0 {
        c.stretch_warp * c.comp_ratio
    } else {
        c.stretch_warp
    };
    let kv = if e_vv < 0.0 {
        c.stretch_weft * c.comp_ratio
    } else {
        c.stretch_weft
    };
    let ks = c.shear;
    let nu = c.poisson.clamp(0.0, 0.48);
    let inv_1mnu2 = 1.0 / (1.0 - nu * nu);
    let sqrt_kukv = (ku * kv).sqrt();

    let s_uu = inv_1mnu2 * (ku * e_uu + nu * sqrt_kukv * e_vv);
    let s_vv = inv_1mnu2 * (nu * sqrt_kukv * e_uu + kv * e_vv);
    let s_uv = ks * gamma_uv;

    let p_u = add(scale(f_u, s_uu), scale(f_v, s_uv));
    let p_v = add(scale(f_u, s_uv), scale(f_v, s_vv));

    let a = c.rest_area;
    let f1 = scale(add(scale(p_u, d00), scale(p_v, d01)), -a);
    let f2 = scale(add(scale(p_u, d10), scale(p_v, d11)), -a);
    let f0 = scale(add(f1, f2), -1.0);
    [f0, f1, f2]
}

/// Compute signed dihedral fold angle in `[-pi, pi]` where `0.0` is flat (coplanar normals).
pub fn signed_dihedral_angle(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> Option<f32> {
    let e = sub(p1, p0);
    let e_len = norm(e);
    if e_len < 1e-8 {
        return None;
    }
    let e_hat = scale(e, 1.0 / e_len);
    let n1 = cross(e, sub(p2, p0));
    let n2 = cross(sub(p3, p0), e);
    let l1 = norm(n1);
    let l2 = norm(n2);
    if l1 < 1e-10 || l2 < 1e-10 {
        return None;
    }
    let n1h = scale(n1, 1.0 / l1);
    let n2h = scale(n2, 1.0 / l2);
    let cos_a = dot(n1h, n2h).clamp(-1.0, 1.0);
    let sin_a = dot(cross(n1h, n2h), e_hat);
    Some(sin_a.atan2(cos_a))
}

/// Effective bending stiffness with MD Buckling Ratio / Buckling Stiffness Dropoff.
#[inline]
pub fn effective_bend_stiffness(b: &BendConstraintPod, abs_dphi: f32) -> f32 {
    if abs_dphi <= b.buckling_angle_rad {
        b.bend_stiff
    } else {
        b.bend_stiff * b.buckling_stiffness.clamp(0.01, 1.0)
    }
}

/// Pure delta computation for anisotropic dihedral bending XPBD with Buckling & Plasticity.
#[allow(clippy::too_many_arguments)]
pub fn compute_bend_buckling_deltas(
    b: &mut BendConstraintPod,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    dt: f32,
) -> Option<[[f32; 3]; 4]> {
    if w0 + w1 + w2 + w3 <= 0.0 || b.bend_stiff <= 0.0 {
        return None;
    }
    let phi = signed_dihedral_angle(p0, p1, p2, p3)?;

    let mut dphi = phi - b.rest_angle;
    if dphi > std::f32::consts::PI {
        dphi -= std::f32::consts::TAU;
    } else if dphi < -std::f32::consts::PI {
        dphi += std::f32::consts::TAU;
    }

    let abs_dphi = dphi.abs();
    if b.plastic_rate > 0.0 && abs_dphi > b.plastic_thresh_rad {
        let excess = abs_dphi - b.plastic_thresh_rad;
        let shift = excess * b.plastic_rate.clamp(0.0, 1.0) * dphi.signum();
        b.rest_angle = (b.rest_angle + shift).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        b.plastic_thresh_rad += excess * b.plastic_hardening.max(0.0) * b.plastic_rate;
        dphi = phi - b.rest_angle;
    }

    let k_eff = effective_bend_stiffness(b, dphi.abs());
    if k_eff <= 1e-12 {
        return None;
    }

    let e = sub(p1, p0);
    let e_len = norm(e);
    if e_len < 1e-8 {
        return None;
    }
    let e_hat = scale(e, 1.0 / e_len);
    let n1 = cross(e, sub(p2, p0));
    let n2 = cross(sub(p3, p0), e);
    let n1_len2 = norm2(n1);
    let n2_len2 = norm2(n2);
    if n1_len2 < 1e-14 || n2_len2 < 1e-14 {
        return None;
    }

    let g2 = scale(n1, -e_len / n1_len2);
    let g3 = scale(n2, -e_len / n2_len2);
    let c0_1 = dot(sub(p2, p1), e_hat) / e_len;
    let c0_2 = dot(sub(p3, p1), e_hat) / e_len;
    let c1_1 = -dot(sub(p2, p0), e_hat) / e_len;
    let c1_2 = -dot(sub(p3, p0), e_hat) / e_len;
    let g0 = add(scale(g2, c0_1), scale(g3, c0_2));
    let g1 = add(scale(g2, c1_1), scale(g3, c1_2));

    let denom = w0 * norm2(g0) + w1 * norm2(g1) + w2 * norm2(g2) + w3 * norm2(g3);
    let alpha = 1.0 / (k_eff * dt * dt * b.rest_edge_len.max(1e-3)).max(1e-12);
    if denom + alpha < 1e-12 {
        return None;
    }
    let dlam = -dphi / (denom + alpha);
    Some([
        scale(g0, w0 * dlam),
        scale(g1, w1 * dlam),
        scale(g2, w2 * dlam),
        scale(g3, w3 * dlam),
    ])
}

/// Anisotropic dihedral bending XPBD with Buckling Stiffness Dropoff and Vellum Plasticity.
pub fn project_bend_buckling(
    b: &mut BendConstraintPod,
    pos: &mut [[f32; 3]],
    inv_mass: &[f32],
    dt: f32,
) {
    let [i0, i1, i2, i3] = [
        b.v[0] as usize,
        b.v[1] as usize,
        b.v[2] as usize,
        b.v[3] as usize,
    ];
    if let Some([d0, d1, d2, d3]) = compute_bend_buckling_deltas(
        b,
        pos[i0],
        pos[i1],
        pos[i2],
        pos[i3],
        inv_mass[i0],
        inv_mass[i1],
        inv_mass[i2],
        inv_mass[i3],
        dt,
    ) {
        pos[i0] = add(pos[i0], d0);
        pos[i1] = add(pos[i1], d1);
        pos[i2] = add(pos[i2], d2);
        pos[i3] = add(pos[i3], d3);
    }
}

/// Pure delta computation for seam/elastic/tape distance constraint.
#[inline]
pub fn compute_seam_deltas(
    s: &SeamConstraintPod,
    pa: [f32; 3],
    pb: [f32; 3],
    wa: f32,
    wb: f32,
    dt: f32,
) -> Option<([f32; 3], [f32; 3])> {
    if wa + wb <= 0.0 {
        return None;
    }
    let diff = sub(pa, pb);
    let len = norm(diff);
    if len < 1e-9 {
        return None;
    }
    let c = len - s.rest_len;
    if s.is_taped == 1 && s.is_elastic == 0 && s.rest_len > 0.0 && c <= 0.0 {
        return None;
    }
    let alpha = s.compliance / (dt * dt).max(1e-12);
    let dlam = -c / (wa + wb + alpha);
    let n = scale(diff, 1.0 / len);
    Some((scale(n, wa * dlam), scale(n, -wb * dlam)))
}

/// Distance constraint for seam pulling, elastic contraction, and seam taping.
pub fn project_seam(s: &SeamConstraintPod, pos: &mut [[f32; 3]], inv_mass: &[f32], dt: f32) {
    let ia = s.v_a as usize;
    let ib = s.v_b as usize;
    if let Some((da, db)) = compute_seam_deltas(s, pos[ia], pos[ib], inv_mass[ia], inv_mass[ib], dt)
    {
        pos[ia] = add(pos[ia], da);
        pos[ib] = add(pos[ib], db);
    }
}

/// Physical button-buttonhole closure constraint (pulls engaged pairs within button shank radius).
pub fn project_button(b: &ButtonConstraintPod, pos: &mut [[f32; 3]], inv_mass: &[f32], dt: f32) {
    if b.engaged == 0 {
        return;
    }
    let ia = b.v_button as usize;
    let ib = b.v_hole as usize;
    if ia >= pos.len() || ib >= pos.len() || ia == ib {
        return;
    }
    let wa = inv_mass[ia];
    let wb = inv_mass[ib];
    if wa + wb <= 0.0 {
        return;
    }
    let diff = sub(pos[ia], pos[ib]);
    let len = norm(diff);
    let target = (b.radius_m * 0.25).max(5e-4);
    if len <= target || len < 1e-9 {
        return;
    }
    let c = len - target;
    let alpha = b.compliance / (dt * dt).max(1e-12);
    let dlam = -c / (wa + wb + alpha);
    let n = scale(diff, 1.0 / len);
    pos[ia] = add(pos[ia], scale(n, wa * dlam));
    pos[ib] = add(pos[ib], scale(n, -wb * dlam));
}

/// Vellum-style barycentric Attach to Geometry with configurable Sliding Rate.
pub fn project_attach(
    a: &mut AttachConstraintPod,
    pos: &mut [[f32; 3]],
    inv_mass: &[f32],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
) {
    let iv = a.cloth_v as usize;
    if inv_mass[iv] <= 0.0 || (a.body_tri as usize) >= body_tris.len() {
        return;
    }
    let tri = body_tris[a.body_tri as usize];
    let p0 = body_verts[tri[0] as usize];
    let p1 = body_verts[tri[1] as usize];
    let p2 = body_verts[tri[2] as usize];

    let cur = pos[iv];
    let (closest, new_bary, normal) = closest_point_on_triangle(cur, p0, p1, p2);
    let anchored = add(
        add(scale(p0, a.bary[0]), scale(p1, a.bary[1])),
        scale(p2, a.bary[2]),
    );
    let slide = a.sliding_rate.clamp(0.0, 1.0);
    let target_surf = add(scale(anchored, 1.0 - slide), scale(closest, slide));
    let target = add(target_surf, scale(normal, a.offset_m));
    let k = a.stiffness.clamp(0.0, 1.0);
    pos[iv] = add(scale(cur, 1.0 - k), scale(target, k));

    for k_i in 0..3 {
        a.bary[k_i] = a.bary[k_i] * (1.0 - slide) + new_bary[k_i] * slide;
    }
}

/// Compute signed closed-shell volume `V = (1/6) * sum(x0 . (x1 x x2))` for triangles in `zone_id`.
pub fn compute_pressure_zone_volume(
    pos: &[[f32; 3]],
    tris: &[[u32; 3]],
    tri_craft: &[TriCraftPod],
    zone_id: i32,
) -> f32 {
    let mut sum6 = 0.0_f64;
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        if ti < tri_craft.len() && tri_craft[ti].pressure_zone_id == zone_id {
            let p0 = pos[a as usize];
            let p1 = pos[b as usize];
            let p2 = pos[c as usize];
            let cr = cross(p1, p2);
            sum6 += dot(p0, cr) as f64;
        }
    }
    (sum6 / 6.0) as f32
}

/// Apply MD / Vellum Pressure forces (`pressure_pa` outward along triangle normal) and
/// XPBD closed-cavity volume conservation (`rest_volume_scale > 0`).
#[allow(clippy::too_many_arguments)]
pub fn apply_pressure_and_volume_constraints(
    pos: &mut [[f32; 3]],
    vel: &mut [[f32; 3]],
    inv_mass: &[f32],
    tris: &[[u32; 3]],
    tri_craft: &[TriCraftPod],
    pressure_zones: &[PressureZoneSpec],
    rest_volumes: &[f32],
    dt: f32,
) {
    if pressure_zones.is_empty() || tri_craft.is_empty() {
        return;
    }
    // 1. Outward normal gauge pressure impulse (`F = P * A * n / 3`) with unconditionally
    //    stable semi-implicit air acoustic radiation impedance damping (`Z_air = rho * c = 413.2 Pa*s/m`).
    //    At static equilibrium (`v_n = 0`), this reproduces the exact gauge pressure `P * A * n / 3`
    //    while preventing thin unpinned panels with trim mass gradients from tumbling chaotically.
    const Z_AIR_PA_S_PER_M: f32 = 413.2;
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        if ti >= tri_craft.len() {
            break;
        }
        let p_pa = tri_craft[ti].pressure_pa;
        if p_pa.abs() < 1e-6 {
            continue;
        }
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        let area_vec = cross(sub(pos[ib], pos[ia]), sub(pos[ic], pos[ia]));
        let two_area = norm(area_vec);
        if two_area < 1e-12 {
            continue;
        }
        let n_hat = scale(area_vec, 1.0 / two_area);
        let area_third = two_area / 6.0;
        for &idx in &[ia, ib, ic] {
            let w = inv_mass[idx];
            if w > 0.0 {
                let vn = dot(vel[idx], n_hat);
                let coeff = w * area_third * dt;
                let dvn = (coeff * (p_pa - Z_AIR_PA_S_PER_M * vn))
                    / (1.0 + coeff * Z_AIR_PA_S_PER_M);
                let dv = scale(n_hat, dvn);
                vel[idx] = add(vel[idx], dv);
                pos[idx] = add(pos[idx], scale(dv, dt));
            }
        }
    }

    // 2. XPBD closed-cavity volume preservation for zones with `rest_volume_scale > 0`
    let n_v = pos.len();
    for (zi, zone) in pressure_zones.iter().enumerate() {
        if zone.rest_volume_scale <= 0.0 || zi >= rest_volumes.len() {
            continue;
        }
        let v_init = rest_volumes[zi];
        if v_init.abs() < 1e-9 {
            continue;
        }
        let v_target = v_init * zone.rest_volume_scale;
        let v_curr = compute_pressure_zone_volume(pos, tris, tri_craft, zi as i32);
        let c_val = v_curr - v_target;
        if c_val.abs() < 1e-9 {
            continue;
        }

        let mut grads = vec![[0.0_f32; 3]; n_v];
        let mut active_verts = Vec::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            if ti < tri_craft.len() && tri_craft[ti].pressure_zone_id == zi as i32 {
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                let p0 = pos[ia];
                let p1 = pos[ib];
                let p2 = pos[ic];
                let g0 = scale(cross(p1, p2), 1.0 / 6.0);
                let g1 = scale(cross(p2, p0), 1.0 / 6.0);
                let g2 = scale(cross(p0, p1), 1.0 / 6.0);
                grads[ia] = add(grads[ia], g0);
                grads[ib] = add(grads[ib], g1);
                grads[ic] = add(grads[ic], g2);
                active_verts.push(ia);
                active_verts.push(ib);
                active_verts.push(ic);
            }
        }
        active_verts.sort_unstable();
        active_verts.dedup();
        let mut denom = 0.0_f32;
        for &vi in &active_verts {
            denom += inv_mass[vi] * norm2(grads[vi]);
        }
        let alpha = zone.volume_compliance / (dt * dt).max(1e-12);
        if denom + alpha > 1e-12 {
            let dlam = -c_val / (denom + alpha);
            for &vi in &active_verts {
                let w = inv_mass[vi];
                if w > 0.0 {
                    pos[vi] = add(pos[vi], scale(grads[vi], w * dlam));
                }
            }
        }
    }
}

/// Apply MD `Solidify` shape-retention damping on vertices belonging to solidified triangles.
/// Preserves sculptural silhouettes (collars, cuffs, lapels) by gently restoring local offsets
/// relative to the solidified panel's moving centroid without pinning global translation.
pub fn apply_solidify_shape_retention(
    pos: &mut [[f32; 3]],
    solidify_rest_pos: &[[f32; 3]],
    inv_mass: &[f32],
    tris: &[[u32; 3]],
    tri_craft: &[TriCraftPod],
    panel_ids: &[u32],
) {
    if tri_craft.is_empty() || solidify_rest_pos.len() != pos.len() {
        return;
    }
    let mut vert_solidify = vec![0.0_f32; pos.len()];
    let mut any_solid = false;
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        if ti < tri_craft.len() && tri_craft[ti].solidify_strength > 1e-4 {
            let s = tri_craft[ti].solidify_strength.clamp(0.0, 1.0);
            for &idx in &[a as usize, b as usize, c as usize] {
                vert_solidify[idx] = vert_solidify[idx].max(s);
            }
            any_solid = true;
        }
    }
    if !any_solid {
        return;
    }

    // Group solidified vertices per panel_id and pull relative coordinates toward rest shape
    let mut max_pid = 0usize;
    for &p in panel_ids {
        max_pid = max_pid.max(p as usize);
    }
    let mut cur_sum = vec![[0.0_f32; 3]; max_pid + 1];
    let mut rest_sum = vec![[0.0_f32; 3]; max_pid + 1];
    let mut cnt = vec![0u32; max_pid + 1];

    for i in 0..pos.len() {
        if vert_solidify[i] > 1e-4 {
            let pid = panel_ids[i] as usize;
            cur_sum[pid] = add(cur_sum[pid], pos[i]);
            rest_sum[pid] = add(rest_sum[pid], solidify_rest_pos[i]);
            cnt[pid] += 1;
        }
    }
    for i in 0..pos.len() {
        let s = vert_solidify[i];
        if s > 1e-4 && inv_mass[i] > 0.0 {
            let pid = panel_ids[i] as usize;
            if cnt[pid] > 0 {
                let inv_c = 1.0 / cnt[pid] as f32;
                let cur_c = scale(cur_sum[pid], inv_c);
                let rest_c = scale(rest_sum[pid], inv_c);
                let target = add(cur_c, sub(solidify_rest_pos[i], rest_c));
                let blend = (s * 0.15).clamp(0.0, 0.35);
                pos[i] = add(scale(pos[i], 1.0 - blend), scale(target, blend));
            }
        }
    }
}

/// Blend dihedral bending `rest_angle` toward current simulated angles for panels with
/// `solidify_angle_strength > 0.0` so sculptural folds lock into their draped angles.
pub fn apply_solidify_angle_retention(
    bends: &mut [BendConstraintPod],
    pos: &[[f32; 3]],
    panel_ids: &[u32],
    panel_solidify_angle_strength: &[f32],
) {
    if panel_solidify_angle_strength.iter().all(|&s| s <= 1e-4) {
        return;
    }
    for bc in bends {
        let pid = panel_ids[bc.v[0] as usize] as usize;
        let s = panel_solidify_angle_strength.get(pid).copied().unwrap_or(0.0);
        if s <= 1e-4 {
            continue;
        }
        if let Some(phi) = signed_dihedral_angle(
            pos[bc.v[0] as usize],
            pos[bc.v[1] as usize],
            pos[bc.v[2] as usize],
            pos[bc.v[3] as usize],
        ) {
            let alpha = (s.clamp(0.0, 1.0) * 0.12).clamp(0.0, 0.25);
            let mut dphi = phi - bc.rest_angle;
            if dphi > std::f32::consts::PI {
                dphi -= std::f32::consts::TAU;
            } else if dphi < -std::f32::consts::PI {
                dphi += std::f32::consts::TAU;
            }
            bc.rest_angle = (bc.rest_angle + alpha * dphi)
                .clamp(-std::f32::consts::PI, std::f32::consts::PI);
        }
    }
}

/// Project an XPBD MD Pin or Panel-to-Avatar Tack constraint holding vertex `cloth_v`
/// to `target` (or within `rest_len_m` of `target`).
pub fn project_pin_tack(
    cloth_v: usize,
    target: [f32; 3],
    rest_len_m: f32,
    stiffness: f32,
    pos: &mut [[f32; 3]],
    inv_mass: &[f32],
    dt: f32,
) {
    if cloth_v >= pos.len() {
        return;
    }
    let w = inv_mass[cloth_v];
    if w <= 0.0 {
        return;
    }
    let compliance = 1.0 / stiffness.max(100.0);
    let alpha = compliance / (dt * dt).max(1e-12);
    let cur = pos[cloth_v];
    let diff = sub(cur, target);
    if rest_len_m <= 1e-6 {
        let coeff = w / (w + alpha);
        pos[cloth_v] = sub(cur, scale(diff, coeff));
    } else {
        let len = norm(diff);
        if len > 1e-9 {
            let c_val = len - rest_len_m;
            let coeff = (w * c_val) / (w + alpha);
            pos[cloth_v] = sub(cur, scale(diff, coeff / len));
        }
    }
}

/// Parallel body-cloth collision with Vellum `Inflate Collisions` (Deflate -> Inflate progressive recovery),
/// Swept-AABB continuous collision detection (CCD) to stop thin-cloth tunneling,
/// and explicit contact-buffer overflow tracking.
#[allow(clippy::too_many_arguments)]
pub fn resolve_body_collisions(
    pos: &mut [[f32; 3]],
    prev_pos: &[[f32; 3]],
    inv_mass: &[f32],
    coll_radius: &[f32],
    body_verts: &[[f32; 3]],
    body_tris: &[[u32; 3]],
    body_bvh: &MortonLbvh,
    params: &SolverParamsPod,
) -> (f32, u32, u32) {
    if params.enable_body_collision == 0 || body_tris.is_empty() {
        return (0.0, 0, 0);
    }
    let deflate_shift = params.deflate_offset_m * (1.0 - params.inflate_progress.clamp(0.0, 1.0));
    let max_hits = params.max_contacts_per_vert as usize;
    let stiffness = params.contact_stiffness.clamp(0.1, 1.0);

    let (max_pen_m, pen_verts, overflow_total) = pos
        .par_iter_mut()
        .enumerate()
        .map(|(i, p_mut)| {
            if inv_mass[i] <= 0.0 {
                return (0.0_f32, 0u32, 0u32);
            }
            let p_cur = *p_mut;
            let p_prev = prev_pos[i];
            let r = coll_radius[i].max(5e-4);
            let search_r = r + deflate_shift.abs() + 0.015;
            // Swept-AABB covers the entire trajectory from prev_pos to pos!
            let q = Aabb::swept_segment(p_prev, p_cur, search_r);
            let mut hits = Vec::with_capacity(max_hits.min(64));
            let ovf = body_bvh.query_aabb(&q, max_hits, &mut hits);

            // 1. Continuous Collision Detection (CCD) check for fast tunneling
            let mut best_toi = f32::INFINITY;
            let mut ccd_cp = p_cur;
            let mut ccd_n = [0.0, 1.0, 0.0];
            if deflate_shift.abs() < 1e-6 && norm2(sub(p_cur, p_prev)) > (r * 0.5).powi(2) {
                for &ti in &hits {
                    let [a, b, c] = body_tris[ti];
                    if let Some((toi, cp, n)) = segment_triangle_ccd_toi(
                        p_prev,
                        p_cur,
                        body_verts[a as usize],
                        body_verts[b as usize],
                        body_verts[c as usize],
                        r,
                    ) && toi < best_toi
                    {
                        best_toi = toi;
                        ccd_cp = cp;
                        ccd_n = n;
                    }
                }
            }

            let mut p_work = p_cur;
            let mut local_pen_m = 0.0_f32;
            let mut local_pen_flag = 0u32;

            if best_toi < f32::INFINITY {
                // Clamp vertex back onto the outside of the collided body triangle
                let sdist = dot(sub(p_work, ccd_cp), ccd_n);
                if sdist < r {
                    if sdist < 0.0 {
                        local_pen_flag = 1;
                        local_pen_m = local_pen_m.max(-sdist);
                    }
                    p_work = add(p_work, scale(ccd_n, r - sdist));
                }
            }

            // 2. Discrete proximity / Inflate Collisions push-out
            let mut best_d2 = f32::INFINITY;
            let mut best_q = p_work;
            let mut best_n = [0.0, 1.0, 0.0];
            for &ti in &hits {
                let [a, b, c] = body_tris[ti];
                let (cp, _, n) = closest_point_on_triangle(
                    p_work,
                    body_verts[a as usize],
                    body_verts[b as usize],
                    body_verts[c as usize],
                );
                let d2 = norm2(sub(p_work, cp));
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_q = cp;
                    best_n = n;
                }
            }
            if best_d2 < f32::INFINITY {
                let eff_q = sub(best_q, scale(best_n, deflate_shift));
                let signed_dist = dot(sub(p_work, eff_q), best_n);
                if signed_dist < r {
                    let pen = r - signed_dist;
                    if signed_dist < 0.0 {
                        local_pen_flag = 1;
                        local_pen_m = local_pen_m.max(-signed_dist);
                    }
                    p_work = add(p_work, scale(best_n, pen * stiffness));
                }
            }

            *p_mut = p_work;
            (local_pen_m, local_pen_flag, ovf)
        })
        .reduce(
            || (0.0_f32, 0u32, 0u32),
            |(m1, c1, o1), (m2, c2, o2)| (m1.max(m2), c1 + c2, o1 + o2),
        );

    (max_pen_m * 1000.0, pen_verts, overflow_total)
}

/// Multi-layer cloth self-collision with parallel LBVH, Vellum `Layer Shock` mass weighting,
/// Thickness-Filtered Codimensional Contact barrier (Vertex-Triangle + Edge-Edge + Swept-AABB CCD).
#[allow(clippy::too_many_arguments)]
pub fn resolve_self_collisions_layer_shock(
    pos: &mut [[f32; 3]],
    prev_pos: &[[f32; 3]],
    inv_mass: &[f32],
    vertex_deactivated: &[bool],
    coll_radius: &[f32],
    layers: &[i32],
    tris: &[[u32; 3]],
    unique_edges: &[[u32; 2]],
    params: &SolverParamsPod,
) -> (u32, u32) {
    if params.enable_self_collision == 0 || tris.is_empty() {
        return (0, 0);
    }
    let n_v = pos.len();
    let is_deact = |vi: usize| -> bool { vertex_deactivated.get(vi).copied().unwrap_or(false) };
    let max_hits = params.max_contacts_per_vert as usize;
    let shock_base = params.layer_shock.max(1.0);
    let stiffness = params.contact_stiffness.clamp(0.2, 1.0);

    // 1. Parallel Swept-AABB build for cloth triangles
    let tri_aabbs: Vec<Aabb> = tris
        .par_iter()
        .map(|&[a, b, c]| {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let pad = coll_radius[ia].max(coll_radius[ib]).max(coll_radius[ic]);
            Aabb::from_points(
                &[pos[ia], pos[ib], pos[ic], prev_pos[ia], prev_pos[ib], prev_pos[ic]],
                pad,
            )
        })
        .collect();
    let bvh = MortonLbvh::build(&tri_aabbs);

    // Compute smooth per-vertex outward normals for directional Layer Shock
    let mut vert_n = vec![[0.0_f32; 3]; n_v];
    for &[a, b, c] in tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if is_deact(ia) || is_deact(ib) || is_deact(ic) {
            continue;
        }
        let n = cross(sub(pos[ib], pos[ia]), sub(pos[ic], pos[ia]));
        vert_n[ia] = add(vert_n[ia], n);
        vert_n[ib] = add(vert_n[ib], n);
        vert_n[ic] = add(vert_n[ic], n);
    }
    vert_n.par_iter_mut().for_each(|vn| {
        let l = norm(*vn);
        if l > 1e-8 {
            *vn = scale(*vn, 1.0 / l);
        }
    });

    // 2. Parallel Vertex-Triangle + Swept CCD contact impulse collection (deterministic per-vertex output)
    // `self_delta` is the exact sequential displacement for vertex `vi` (applied at 1.0x without 1/sqrt(c) dampening);
    // `tri_deltas` are the reaction impulses on impacted triangle corners (averaged safely across hits).
    type VtHitRecord = (usize, [f32; 3], Vec<(usize, [f32; 3])>, u32);
    let vt_records: Vec<VtHitRecord> = (0..n_v)
        .into_par_iter()
        .map(|vi| {
            let wi = inv_mass[vi];
            if wi <= 0.0 || is_deact(vi) {
                return (vi, [0.0; 3], Vec::new(), 0u32);
            }
            let ri = coll_radius[vi];
            let qpad = ri * 4.0 + 0.004;
            let q = Aabb::swept_segment(prev_pos[vi], pos[vi], qpad);
            let mut hits = Vec::with_capacity(max_hits.min(64));
            let ovf = bvh.query_aabb_filtered(&q, max_hits, &mut hits, |ti| {
                let [a, b, c] = tris[ti];
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                vi != ia
                    && vi != ib
                    && vi != ic
                    && !is_deact(ia)
                    && !is_deact(ib)
                    && !is_deact(ic)
            });

            let mut tri_deltas: Vec<(usize, [f32; 3])> = Vec::new();
            let vn_i = vert_n[vi];
            let p_orig = pos[vi];
            let mut p_vi = p_orig;

            for &ti in &hits {
                let [a, b, c] = tris[ti];
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                let r_tri = (coll_radius[ia] + coll_radius[ib] + coll_radius[ic]) / 3.0;
                let min_sep = ri + r_tri;

                let tri_layer = layers[ia];
                let vert_layer = layers[vi];
                let tri_frozen =
                    inv_mass[ia] <= 0.0 && inv_mass[ib] <= 0.0 && inv_mass[ic] <= 0.0;

                // Swept CCD guard against rapid same-layer cloth-cloth tunneling or frozen panel obstacles
                if (vert_layer == tri_layer || tri_frozen)
                    && let Some((_toi, ccd_cp, ccd_n)) = segment_triangle_ccd_toi(
                        prev_pos[vi],
                        p_vi,
                        pos[ia],
                        pos[ib],
                        pos[ic],
                        min_sep,
                    )
                {
                    let sdist = dot(sub(p_vi, ccd_cp), ccd_n);
                    if sdist < min_sep {
                        let pen = (min_sep - sdist) * if tri_frozen { 1.0 } else { stiffness };
                        if tri_frozen {
                            p_vi = add(p_vi, scale(ccd_n, pen));
                        } else {
                            let push = scale(ccd_n, pen * 0.75);
                            p_vi = add(p_vi, push);
                            let tri_push = scale(ccd_n, -pen * 0.25 / 3.0);
                            tri_deltas.push((ia, tri_push));
                            tri_deltas.push((ib, tri_push));
                            tri_deltas.push((ic, tri_push));
                        }
                    }
                }

                let (cp, bary, tri_n) = closest_point_on_triangle(p_vi, pos[ia], pos[ib], pos[ic]);
                let diff = sub(p_vi, cp);
                let dist = norm(diff);
                let co_oriented = dot(vn_i, tri_n) > 0.1;

                if tri_frozen {
                    let prev_side = dot(sub(prev_pos[vi], cp), tri_n);
                    let obs_n = if prev_side < -1e-9 {
                        scale(tri_n, -1.0)
                    } else if prev_side > 1e-9 {
                        tri_n
                    } else if dot(diff, tri_n) < 0.0 {
                        scale(tri_n, -1.0)
                    } else {
                        tri_n
                    };
                    let sdist = dot(diff, obs_n);
                    if sdist < min_sep && dist < min_sep * 4.0 + 0.008 {
                        let pen = min_sep - sdist;
                        let corr = pen * stiffness.max(0.9);
                        p_vi = add(p_vi, scale(obs_n, corr));
                    }
                } else if vert_layer > tri_layer && co_oriented {
                    let sdist = dot(diff, tri_n);
                    if sdist < min_sep && dist < min_sep * 4.0 + 0.004 {
                        let pen = min_sep - sdist;
                        let shock = shock_base.powi((vert_layer - tri_layer).min(4));
                        let w_vert_eff = wi;
                        let w_tri_avg = (inv_mass[ia] + inv_mass[ib] + inv_mass[ic]) / (3.0 * shock);
                        let w_sum = w_vert_eff + w_tri_avg;
                        if w_sum > 1e-12 {
                            let corr = pen * stiffness;
                            let dv = scale(tri_n, corr * (w_vert_eff / w_sum));
                            p_vi = add(p_vi, dv);
                            let tri_shift = -corr * (w_tri_avg / w_sum);
                            tri_deltas.push((ia, scale(tri_n, tri_shift * bary[0])));
                            tri_deltas.push((ib, scale(tri_n, tri_shift * bary[1])));
                            tri_deltas.push((ic, scale(tri_n, tri_shift * bary[2])));
                        }
                    }
                } else if dist < min_sep && dist > 1e-9 {
                    let dir = scale(diff, 1.0 / dist);
                    let pen = min_sep - dist;
                    let shock = if vert_layer < tri_layer {
                        shock_base.powi((tri_layer - vert_layer).min(4))
                    } else {
                        1.0
                    };
                    let w_vert_eff = wi / shock;
                    let w_tri_avg = (inv_mass[ia] + inv_mass[ib] + inv_mass[ic]) / 3.0;
                    let w_sum = w_vert_eff + w_tri_avg;
                    if w_sum > 1e-12 {
                        let corr = pen * stiffness;
                        let dv = scale(dir, corr * (w_vert_eff / w_sum));
                        p_vi = add(p_vi, dv);
                        let tri_shift = -corr * (w_tri_avg / w_sum);
                        tri_deltas.push((ia, scale(dir, tri_shift * bary[0])));
                        tri_deltas.push((ib, scale(dir, tri_shift * bary[1])));
                        tri_deltas.push((ic, scale(dir, tri_shift * bary[2])));
                    }
                }
            }
            (vi, sub(p_vi, p_orig), tri_deltas, ovf)
        })
        .collect();

    // Deterministic scatter of VT deltas (bit-for-bit invariant to Rayon thread count)
    let mut self_deltas = vec![[0.0_f32; 3]; n_v];
    let mut tri_sum = vec![[0.0_f32; 3]; n_v];
    let mut tri_cnt = vec![0u32; n_v];
    let mut overflow_total = 0u32;
    for (vi, sd, t_deltas, ovf) in vt_records {
        overflow_total += ovf;
        self_deltas[vi] = sd;
        for (idx, d) in t_deltas {
            if inv_mass[idx] > 0.0 && !is_deact(idx) {
                tri_sum[idx] = add(tri_sum[idx], d);
                tri_cnt[idx] += 1;
            }
        }
    }
    pos.par_iter_mut().enumerate().for_each(|(i, p)| {
        let mut d = self_deltas[i];
        let c = tri_cnt[i];
        if c > 0 {
            d = add(d, scale(tri_sum[i], 1.0 / c as f32));
        }
        *p = add(*p, d);
    });

    // 3. Parallel Edge-Edge (EE) self-collision pass for same-layer crossing crease/hem edges
    // (Cross-layer separation is handled directionally by signed Layer Shock VT above.)
    if !unique_edges.is_empty() {
        let edge_aabbs: Vec<Aabb> = unique_edges
            .par_iter()
            .map(|&[a, b]| {
                let (ia, ib) = (a as usize, b as usize);
                let pad = coll_radius[ia].max(coll_radius[ib]);
                Aabb::from_points(&[pos[ia], pos[ib]], pad)
            })
            .collect();
        let edge_bvh = MortonLbvh::build(&edge_aabbs);

        let ee_records: Vec<Vec<(usize, [f32; 3])>> = unique_edges
            .par_iter()
            .enumerate()
            .map(|(ei, &[a0, a1])| {
                let (ia0, ia1) = (a0 as usize, a1 as usize);
                if is_deact(ia0) || is_deact(ia1) {
                    return Vec::new();
                }
                let wa = 0.5 * (inv_mass[ia0] + inv_mass[ia1]);
                if wa <= 0.0 {
                    return Vec::new();
                }
                let la = layers[ia0];
                let ra = 0.5 * (coll_radius[ia0] + coll_radius[ia1]);
                let q = Aabb::from_points(&[pos[ia0], pos[ia1]], ra * 2.5);
                let mut hits = Vec::with_capacity(16);
                let _ = edge_bvh.query_aabb_filtered(&q, 16, &mut hits, |ej| {
                    if ej <= ei {
                        return false;
                    }
                    let [b0, b1] = unique_edges[ej];
                    !is_deact(b0 as usize)
                        && !is_deact(b1 as usize)
                        && layers[b0 as usize] == la
                        && b0 != a0
                        && b0 != a1
                        && b1 != a0
                        && b1 != a1
                });
                let mut out = Vec::new();
                for ej in hits {
                    let [b0, b1] = unique_edges[ej];
                    let (ib0, ib1) = (b0 as usize, b1 as usize);
                    let wb = 0.5 * (inv_mass[ib0] + inv_mass[ib1]);
                    if wa + wb <= 0.0 {
                        continue;
                    }
                    let rb = 0.5 * (coll_radius[ib0] + coll_radius[ib1]);
                    let min_sep = ra + rb;
                    let (c1, c2, s, t, d2) =
                        closest_points_segments(pos[ia0], pos[ia1], pos[ib0], pos[ib1]);
                    if d2 < min_sep * min_sep && d2 > 1e-12 {
                        let dist = d2.sqrt();
                        let dir = scale(sub(c1, c2), 1.0 / dist);
                        let pen = (min_sep - dist) * stiffness * 0.5;
                        let wsum = wa + wb;
                        if wsum > 1e-12 {
                            let pa_shift = pen * (wa / wsum);
                            let pb_shift = -pen * (wb / wsum);
                            out.push((ia0, scale(dir, pa_shift * (1.0 - s))));
                            out.push((ia1, scale(dir, pa_shift * s)));
                            out.push((ib0, scale(dir, pb_shift * (1.0 - t))));
                            out.push((ib1, scale(dir, pb_shift * t)));
                        }
                    }
                }
                out
            })
            .collect();

        let mut ee_sum = vec![[0.0_f32; 3]; n_v];
        let mut ee_cnt = vec![0u32; n_v];
        for rec in ee_records {
            for (idx, d) in rec {
                if inv_mass[idx] > 0.0 && !is_deact(idx) {
                    ee_sum[idx] = add(ee_sum[idx], d);
                    ee_cnt[idx] += 1;
                }
            }
        }
        pos.par_iter_mut().enumerate().for_each(|(i, p)| {
            let c = ee_cnt[i];
            if c > 0 {
                *p = add(*p, scale(ee_sum[i], 1.0 / c as f32));
            }
        });
    }

    // 4. Post-resolution audit for remaining layer inversions (parallel)
    let layer_inversions: u32 = (0..n_v)
        .into_par_iter()
        .map(|vi| {
            if inv_mass[vi] <= 0.0 || is_deact(vi) {
                return 0u32;
            }
            let ri = coll_radius[vi];
            let qpad = ri * 4.0 + 0.004;
            let q = Aabb::from_points(&[pos[vi]], qpad);
            let mut hits = Vec::with_capacity(16);
            let _ = bvh.query_aabb_filtered(&q, 16, &mut hits, |ti| {
                let [a, b, c] = tris[ti];
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                vi != ia
                    && vi != ib
                    && vi != ic
                    && !is_deact(ia)
                    && !is_deact(ib)
                    && !is_deact(ic)
            });
            let mut inv = 0u32;
            for &ti in &hits {
                let [a, b, c] = tris[ti];
                let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                if layers[vi] > layers[ia] {
                    let (cp, _, tri_n) =
                        closest_point_on_triangle(pos[vi], pos[ia], pos[ib], pos[ic]);
                    if dot(vert_n[vi], tri_n) > 0.1 {
                        let diff = sub(pos[vi], cp);
                        if norm(diff) < (ri + coll_radius[ia]) * 4.0 + 0.004
                            && dot(diff, tri_n) < -1e-4
                        {
                            inv += 1;
                        }
                    }
                }
            }
            inv
        })
        .sum();

    (layer_inversions, overflow_total)
}
