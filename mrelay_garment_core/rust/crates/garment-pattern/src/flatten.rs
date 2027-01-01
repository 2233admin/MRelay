//! 3D-Pen Surface Flattening (MD 3D Pen / Flatten) via LSCM + ARAP in pure Rust.
//!
//! Takes any disk-topology 3D surface mesh patch `(verts_3d, tris)` (e.g. drawn on an avatar
//! torso/sleeve surface), computes an initial Least Squares Conformal Map (LSCM) with two
//! pinned boundary anchors, refines it via Local-Global As-Rigid-As-Possible (ARAP) iterations
//! using a sparse Conjugate Gradient solver, and extracts an oriented CCW 2D `PanelSpecV2`.

use crate::PatternError;
use crate::ops::{clean_loop_ccw, signed_area_2d};
use garment_ir::{MeshMode, NamedEdge, PanelSpecV2};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        (a[0] - b[0]) as f64,
        (a[1] - b[1]) as f64,
        (a[2] - b[2]) as f64,
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Per-triangle local isometric 2D embedding `(x0=(0,0), x1=(l,0), x2=(x2x, x2y))`.
struct LocalTri2D {
    v: [usize; 3],
    p1: [f64; 2],
    p2: [f64; 2],
    area: f64,
    /// Cotangent weights opposite vertices [0, 1, 2] -> edges (1,2), (2,0), (0,1).
    cot: [f64; 3],
}

fn build_local_tris(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> Result<Vec<LocalTri2D>, PatternError> {
    let mut out = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
            return Err(PatternError::FlattenFailed("triangle vertex index out of range".into()));
        }
        let e1 = sub3(verts[ib], verts[ia]);
        let e2 = sub3(verts[ic], verts[ia]);
        let l1 = norm3(e1);
        let cr = cross3(e1, e2);
        let dbl_area = norm3(cr);
        if l1 < 1e-10 || dbl_area < 1e-12 {
            continue;
        }
        let x1 = l1;
        let x2 = dot3(e1, e2) / l1;
        let y2 = dbl_area / l1;

        // Cotangents at vertices 0, 1, 2
        let e_ab = e1;
        let e_ac = e2;
        let e_bc = sub3(verts[ic], verts[ib]);
        let cot0 = (dot3(e_ab, e_ac) / dbl_area).clamp(0.05, 50.0);
        let cot1 = (dot3([-e_ab[0], -e_ab[1], -e_ab[2]], e_bc) / dbl_area).clamp(0.05, 50.0);
        let cot2 = (dot3([-e_ac[0], -e_ac[1], -e_ac[2]], [-e_bc[0], -e_bc[1], -e_bc[2]]) / dbl_area)
            .clamp(0.05, 50.0);

        out.push(LocalTri2D {
            v: [ia, ib, ic],
            p1: [x1, 0.0],
            p2: [x2, y2],
            area: 0.5 * dbl_area,
            cot: [cot0, cot1, cot2],
        });
    }
    if out.is_empty() {
        return Err(PatternError::FlattenFailed("no valid non-degenerate triangles".into()));
    }
    Ok(out)
}

/// Extract ordered boundary vertex loop of a disk-topology triangle mesh.
fn extract_boundary_loop(tris: &[[u32; 3]]) -> Result<Vec<usize>, PatternError> {
    let mut directed: HashSet<(usize, usize)> = HashSet::new();
    for &[a, b, c] in tris {
        directed.insert((a as usize, b as usize));
        directed.insert((b as usize, c as usize));
        directed.insert((c as usize, a as usize));
    }
    let mut next_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for &(u, v) in &directed {
        if !directed.contains(&(v, u)) {
            next_map.entry(u).or_default().push(v);
        }
    }
    if next_map.is_empty() {
        return Err(PatternError::FlattenFailed(
            "mesh has no open boundary (closed shell cannot be flattened without a seam cut)".into(),
        ));
    }

    // Trace the longest boundary cycle (outer boundary)
    let mut visited: HashSet<usize> = HashSet::new();
    let mut best_loop: Vec<usize> = Vec::new();
    let keys: Vec<usize> = next_map.keys().copied().collect();
    for start in keys {
        if visited.contains(&start) {
            continue;
        }
        let mut cycle = Vec::new();
        let mut cur = start;
        for _ in 0..=next_map.len() {
            if !visited.insert(cur) {
                break;
            }
            cycle.push(cur);
            if let Some(nxts) = next_map.get(&cur) {
                if let Some(&nx) = nxts.iter().find(|&&v| !visited.contains(&v) || v == start) {
                    cur = nx;
                    if cur == start {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if cycle.len() > best_loop.len() {
            best_loop = cycle;
        }
    }
    if best_loop.len() < 3 {
        return Err(PatternError::FlattenFailed(
            "boundary loop has fewer than 3 vertices".into(),
        ));
    }
    Ok(best_loop)
}

/// Sparse symmetric positive definite linear solver via preconditioned Conjugate Gradient.
fn solve_spd_cg(
    n: usize,
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
    x: &mut [f64],
    max_iters: usize,
    tol: f64,
) {
    let mut r = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut p = vec![0.0_f64; n];
    let mut ap = vec![0.0_f64; n];
    let mut inv_diag = vec![1.0_f64; n];

    for i in 0..n {
        let mut ax = 0.0;
        for &(j, val) in &rows[i] {
            ax += val * x[j];
            if i == j && val.abs() > 1e-14 {
                inv_diag[i] = 1.0 / val;
            }
        }
        r[i] = rhs[i] - ax;
        z[i] = r[i] * inv_diag[i];
        p[i] = z[i];
    }

    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);

    for _ in 0..max_iters {
        let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r_norm <= tol * rhs_norm {
            break;
        }
        for i in 0..n {
            let mut sum = 0.0;
            for &(j, val) in &rows[i] {
                sum += val * p[j];
            }
            ap[i] = sum;
        }
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.abs() < 1e-24 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz.max(1e-30);
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
}

/// Closest 2x2 proper rotation `R` (`det(R) = +1`) to 2x2 matrix `J = [[a, b], [c, d]]`.
#[inline]
fn polar_rotation_2x2(a: f64, b: f64, c: f64, d: f64) -> [[f64; 2]; 2] {
    // Closed-form 2D polar decomposition: R maximizes trace(R^T J) -> angle = atan2(c - b, a + d)
    let cos_num = a + d;
    let sin_num = c - b;
    let len = cos_num.hypot(sin_num);
    if len < 1e-14 {
        [[1.0, 0.0], [0.0, 1.0]]
    } else {
        let cs = cos_num / len;
        let sn = sin_num / len;
        [[cs, -sn], [sn, cs]]
    }
}

/// Output of 3D-Pen LSCM + ARAP Surface Flattening.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlattenResult {
    pub panel: PanelSpecV2,
    pub uv: Vec<[f32; 2]>,
    pub area_distortion_pct: f32,
    pub angle_distortion_deg: f32,
    pub boundary_loop_len: usize,
}

/// Flatten a 3D surface patch onto 2D using LSCM initialization + ARAP local-global refinement.
pub fn flatten_3d_patch_lscm_arap(
    panel_id: &str,
    fabric: &str,
    verts_3d: &[[f32; 3]],
    tris: &[[u32; 3]],
    arap_iters: usize,
    pd_mm: f32,
) -> Result<FlattenResult, PatternError> {
    let n = verts_3d.len();
    if n < 3 || tris.is_empty() {
        return Err(PatternError::FlattenFailed("empty mesh patch".into()));
    }
    let local_tris = build_local_tris(verts_3d, tris)?;
    let boundary = extract_boundary_loop(tris)?;

    // 1. Pick two farthest boundary vertices as LSCM pins separated by their true 3D distance
    let mut pin_a = boundary[0];
    let mut pin_b = boundary[boundary.len() / 2];
    let mut max_d = -1.0_f64;
    for &va in &boundary {
        for &vb in &boundary {
            let d = norm3(sub3(verts_3d[va], verts_3d[vb]));
            if d > max_d {
                max_d = d;
                pin_a = va;
                pin_b = vb;
            }
        }
    }
    if max_d < 1e-6 {
        return Err(PatternError::FlattenFailed("degenerate boundary span".into()));
    }

    // 2. Build LSCM normal equations (2N x 2N SPD via Dirichlet + conformal area term)
    // Conformal energy per triangle: E_c = sum_t [ 0.5*cot_k*(||u_i-u_j||^2 + ||v_i-v_j||^2) - Area_2D(t) ]
    let dim = 2 * n;
    let mut mat_map: Vec<HashMap<usize, f64>> = vec![HashMap::new(); dim];
    let mut add_entry = |r: usize, c: usize, val: f64| {
        *mat_map[r].entry(c).or_insert(0.0) += val;
    };

    for lt in &local_tris {
        let [i0, i1, i2] = lt.v;
        let edges = [(i1, i2, lt.cot[0]), (i2, i0, lt.cot[1]), (i0, i1, lt.cot[2])];
        for (a, b, w) in edges {
            // Dirichlet term on u and v
            add_entry(2 * a, 2 * a, w);
            add_entry(2 * b, 2 * b, w);
            add_entry(2 * a, 2 * b, -w);
            add_entry(2 * b, 2 * a, -w);

            add_entry(2 * a + 1, 2 * a + 1, w);
            add_entry(2 * b + 1, 2 * b + 1, w);
            add_entry(2 * a + 1, 2 * b + 1, -w);
            add_entry(2 * b + 1, 2 * a + 1, -w);
        }
        // Conformal skew-symmetric area coupling: -0.5 * sum_edges (u_a*v_b - u_b*v_a)
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            add_entry(2 * a, 2 * b + 1, -0.5);
            add_entry(2 * b + 1, 2 * a, -0.5);
            add_entry(2 * b, 2 * a + 1, 0.5);
            add_entry(2 * a + 1, 2 * b, 0.5);
        }
    }

    // Soft-penalty pin constraints for pin_a -> (0, 0) and pin_b -> (max_d, 0)
    let mut rhs = vec![0.0_f64; dim];
    let penalty = 1e6_f64;
    for &(pv, target) in &[(pin_a, [0.0, 0.0]), (pin_b, [max_d, 0.0])] {
        add_entry(2 * pv, 2 * pv, penalty);
        add_entry(2 * pv + 1, 2 * pv + 1, penalty);
        rhs[2 * pv] += penalty * target[0];
        rhs[2 * pv + 1] += penalty * target[1];
    }

    let rows: Vec<Vec<(usize, f64)>> = mat_map
        .into_iter()
        .map(|m| m.into_iter().collect())
        .collect();
    let mut sol = vec![0.0_f64; dim];
    solve_spd_cg(dim, &rows, &rhs, &mut sol, 400, 1e-8);

    let mut uv: Vec<[f64; 2]> = (0..n).map(|i| [sol[2 * i], sol[2 * i + 1]]).collect();

    // Scale LSCM output to match exact total 3D surface area before ARAP
    let area_3d: f64 = local_tris.iter().map(|t| t.area).sum();
    let area_2d_init: f64 = local_tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.v;
            0.5 * ((uv[b][0] - uv[a][0]) * (uv[c][1] - uv[a][1])
                - (uv[b][1] - uv[a][1]) * (uv[c][0] - uv[a][0]))
        })
        .sum();
    if area_2d_init < 0.0 {
        for p in &mut uv {
            p[1] = -p[1];
        }
    }
    let scale_init = (area_3d / area_2d_init.abs().max(1e-12)).sqrt();
    for p in &mut uv {
        p[0] *= scale_init;
        p[1] *= scale_init;
    }

    // 3. Build fixed cotangent Laplacian matrix for ARAP global step (with pin_a anchored at origin)
    let mut lap_map: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
    for lt in &local_tris {
        let [i0, i1, i2] = lt.v;
        for (a, b, w) in [(i1, i2, lt.cot[0]), (i2, i0, lt.cot[1]), (i0, i1, lt.cot[2])] {
            *lap_map[a].entry(a).or_insert(0.0) += w;
            *lap_map[b].entry(b).or_insert(0.0) += w;
            *lap_map[a].entry(b).or_insert(0.0) -= w;
            *lap_map[b].entry(a).or_insert(0.0) -= w;
        }
    }
    *lap_map[pin_a].entry(pin_a).or_insert(0.0) += penalty;
    let lap_rows: Vec<Vec<(usize, f64)>> = lap_map.into_iter().map(|m| m.into_iter().collect()).collect();

    let mut ux: Vec<f64> = uv.iter().map(|p| p[0]).collect();
    let mut uy: Vec<f64> = uv.iter().map(|p| p[1]).collect();

    // 4. ARAP Local-Global iterations
    for _ in 0..arap_iters.clamp(1, 30) {
        let mut bx = vec![0.0_f64; n];
        let mut by = vec![0.0_f64; n];

        for lt in &local_tris {
            let [i0, i1, i2] = lt.v;
            let q0 = [0.0_f64, 0.0];
            let q1 = lt.p1;
            let q2 = lt.p2;
            let u0 = [ux[i0], uy[i0]];
            let u1 = [ux[i1], uy[i1]];
            let u2 = [ux[i2], uy[i2]];

            // Local step: best-fit 2x2 rotation R_t minimizing sum w_ij ||(u_i - u_j) - R_t (q_i - q_j)||^2
            let edges_local = [
                (i1, i2, q1, q2, u1, u2, lt.cot[0]),
                (i2, i0, q2, q0, u2, u0, lt.cot[1]),
                (i0, i1, q0, q1, u0, u1, lt.cot[2]),
            ];
            let mut s00 = 0.0;
            let mut s01 = 0.0;
            let mut s10 = 0.0;
            let mut s11 = 0.0;
            for &(_, _, qa, qb, ua, ub, w) in &edges_local {
                let dq = [qa[0] - qb[0], qa[1] - qb[1]];
                let du = [ua[0] - ub[0], ua[1] - ub[1]];
                s00 += w * du[0] * dq[0];
                s01 += w * du[0] * dq[1];
                s10 += w * du[1] * dq[0];
                s11 += w * du[1] * dq[1];
            }
            let rot = polar_rotation_2x2(s00, s01, s10, s11);

            // Accumulate global RHS
            for &(a, b, qa, qb, _, _, w) in &edges_local {
                let dq = [qa[0] - qb[0], qa[1] - qb[1]];
                let rdq_x = rot[0][0] * dq[0] + rot[0][1] * dq[1];
                let rdq_y = rot[1][0] * dq[0] + rot[1][1] * dq[1];
                bx[a] += w * rdq_x;
                bx[b] -= w * rdq_x;
                by[a] += w * rdq_y;
                by[b] -= w * rdq_y;
            }
        }

        bx[pin_a] += penalty * ux[pin_a];
        by[pin_a] += penalty * uy[pin_a];
        solve_spd_cg(n, &lap_rows, &bx, &mut ux, 200, 1e-7);
        solve_spd_cg(n, &lap_rows, &by, &mut uy, 200, 1e-7);
    }

    // Center UV coordinates neatly in positive quadrant starting at (0, 0)
    let min_u = ux.iter().copied().fold(f64::INFINITY, f64::min);
    let min_v = uy.iter().copied().fold(f64::INFINITY, f64::min);
    let uv_f32: Vec<[f32; 2]> = (0..n)
        .map(|i| [(ux[i] - min_u) as f32, (uy[i] - min_v) as f32])
        .collect();

    // Measure area & angle distortion relative to 3D triangles
    let mut area_err_sum = 0.0_f64;
    let mut angle_err_sum = 0.0_f64;
    let mut angle_cnt = 0usize;
    for lt in &local_tris {
        let [a, b, c] = lt.v;
        let ua = uv_f32[a];
        let ub = uv_f32[b];
        let uc = uv_f32[c];
        let a2d = 0.5
            * (((ub[0] - ua[0]) as f64) * ((uc[1] - ua[1]) as f64)
                - ((ub[1] - ua[1]) as f64) * ((uc[0] - ua[0]) as f64))
            .abs();
        area_err_sum += (a2d - lt.area).abs();

        // Compare interior angle at vertex a
        let v3_1 = sub3(verts_3d[b], verts_3d[a]);
        let v3_2 = sub3(verts_3d[c], verts_3d[a]);
        let ang3 = (dot3(v3_1, v3_2) / (norm3(v3_1) * norm3(v3_2)).max(1e-12))
            .clamp(-1.0, 1.0)
            .acos();
        let v2_1 = [(ub[0] - ua[0]) as f64, (ub[1] - ua[1]) as f64];
        let v2_2 = [(uc[0] - ua[0]) as f64, (uc[1] - ua[1]) as f64];
        let l21 = v2_1[0].hypot(v2_1[1]).max(1e-12);
        let l22 = v2_2[0].hypot(v2_2[1]).max(1e-12);
        let ang2 = ((v2_1[0] * v2_2[0] + v2_1[1] * v2_2[1]) / (l21 * l22))
            .clamp(-1.0, 1.0)
            .acos();
        angle_err_sum += (ang3 - ang2).abs().to_degrees();
        angle_cnt += 1;
    }

    let mut outer_loop: Vec<[f32; 2]> = boundary.iter().map(|&vi| uv_f32[vi]).collect();
    if signed_area_2d(&outer_loop) < 0.0 {
        outer_loop.reverse();
    }
    outer_loop = clean_loop_ccw(&outer_loop);
    let m = outer_loop.len();
    let named_edges = (0..m)
        .map(|i| NamedEdge {
            name: format!("edge_{i}"),
            vertex_indices: vec![i, (i + 1) % m],
        })
        .collect();

    let panel = PanelSpecV2 {
        id: panel_id.into(),
        fabric: fabric.into(),
        layer: 0,
        grain_deg: 0.0,
        particle_distance_mm: pd_mm,
        mesh_mode: MeshMode::Tri,
        outer_loop,
        named_edges,
        holes: vec![],
        internal_lines: vec![],
        zones: vec![],
        local_refinements: vec![],
        arrange: None,
        ..Default::default()
    };

    Ok(FlattenResult {
        boundary_loop_len: panel.outer_loop.len(),
        panel,
        uv: uv_f32,
        area_distortion_pct: ((area_err_sum / area_3d.max(1e-12)) * 100.0) as f32,
        angle_distortion_deg: if angle_cnt > 0 {
            (angle_err_sum / angle_cnt as f64) as f32
        } else {
            0.0
        },
    })
}
