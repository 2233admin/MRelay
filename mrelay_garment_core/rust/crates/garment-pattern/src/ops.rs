//! Marvelous Designer / CLO 3D-grade 2D Pattern Operations (v0.3.0 Topology-Preserving Kernel):
//! - Self-intersection-free miter & variable polygon offsetting
//! - Non-destructive Seam Allowance (`outer_loop` Sew Line invariant; Cut Line in `cut_loop`)
//! - Topology-preserving Cut & Cut-and-Sew by line or arbitrary polyline (`*_with_remap`)
//! - Topology-preserving Merge along shared edge (`*_with_remap`)
//! - Topology-preserving Unfold & Symmetric Clone (`*_with_remap`)
//! - Index-safe Edge V-Dart & Topology-preserving Dart Rotation / Transfer (`*_with_remap`)
//! - True boundary-splitting Slash & Spread (Fullness: Pivot angular flare & Parallel gather)
//! - Trace Internal Shape, Convert Internal Line to Hole, Add Notch
//! - Pleats Fold Generator (Knife, Box, Inverted)
//! - Rule-Based & True Point-Wise ASTM D6673 Grading

use crate::PatternError;
use crate::brep::{compute_non_destructive_cut_loop, promote_panel_to_brep};
use crate::curve::{dist2d, extract_named_edge_points, polyline_arc_length, sample_polyline_at_u};
use garment_ir::{
    ArrangeSpecV2, BvGroup, CurveSegmentKind, EdgeRef, EdgeRemapEntry, InternalLine, LocalZone,
    NamedEdge, NotchSpec, PanelSpecV2, PointGradeRule, ReverseMode, SeamSpecV2, SeamType,
    SublayerOrder, SuperimposeMode, TopologyRemapReport,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub fn signed_area_2d(pts: &[[f32; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        s += (a[0] as f64) * (b[1] as f64) - (b[0] as f64) * (a[1] as f64);
    }
    0.5 * s
}

pub fn point_in_poly_2d(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let px = p[0] as f64;
    let py = p[1] as f64;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0] as f64;
        let yi = poly[i][1] as f64;
        let xj = poly[j][0] as f64;
        let yj = poly[j][1] as f64;
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Remove near-duplicate vertices and ensure CCW outer loop orientation.
pub fn clean_loop_ccw(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut cleaned: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if cleaned.last().is_none_or(|&q| dist2d(p, q) > 1e-5) {
            cleaned.push(p);
        }
    }
    if cleaned.len() > 2 && dist2d(cleaned[0], *cleaned.last().unwrap()) <= 1e-5 {
        cleaned.pop();
    }
    if signed_area_2d(&cleaned) < 0.0 {
        cleaned.reverse();
    }
    cleaned
}

fn dedup_loop_preserve_order(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if out.last().is_none_or(|&q| dist2d(p, q) > eps) {
            out.push(p);
        }
    }
    if out.len() > 2 && dist2d(out[0], *out.last().unwrap()) <= eps {
        out.pop();
    }
    out
}

/// Exact 2D segment-segment intersection in f64 returning `(t_ab, t_cd, point)` when segments
/// `(a, b)` and `(c, d)` intersect within `[0, 1] x [0, 1]`.
fn segment_intersection_2d(
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    d: [f32; 2],
) -> Option<(f32, f32, [f32; 2])> {
    let rx = (b[0] - a[0]) as f64;
    let ry = (b[1] - a[1]) as f64;
    let sx = (d[0] - c[0]) as f64;
    let sy = (d[1] - c[1]) as f64;
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let qpx = (c[0] - a[0]) as f64;
    let qpy = (c[1] - a[1]) as f64;
    let t = (qpx * sy - qpy * sx) / denom;
    let u = (qpx * ry - qpy * rx) / denom;
    if (-1e-7..=1.0 + 1e-7).contains(&t) && (-1e-7..=1.0 + 1e-7).contains(&u) {
        let tc = t.clamp(0.0, 1.0);
        let uc = u.clamp(0.0, 1.0);
        let pt = [(a[0] as f64 + tc * rx) as f32, (a[1] as f64 + tc * ry) as f32];
        Some((tc as f32, uc as f32, pt))
    } else {
        None
    }
}

/// Infinite 2D line intersection of lines through `(a, b)` and `(c, d)`.
fn line_intersection_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> Option<[f32; 2]> {
    let rx = (b[0] - a[0]) as f64;
    let ry = (b[1] - a[1]) as f64;
    let sx = (d[0] - c[0]) as f64;
    let sy = (d[1] - c[1]) as f64;
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-11 {
        return None;
    }
    let qpx = (c[0] - a[0]) as f64;
    let qpy = (c[1] - a[1]) as f64;
    let t = (qpx * sy - qpy * sx) / denom;
    Some([(a[0] as f64 + t * rx) as f32, (a[1] as f64 + t * ry) as f32])
}

/// Check whether a closed 2D polygon has any non-adjacent self-intersecting edges.
pub fn has_self_intersections(poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = poly[j];
            let d = poly[(j + 1) % n];
            if let Some((t, u, _)) = segment_intersection_2d(a, b, c, d) {
                // Ignore pure grazing at endpoints if segments are nearly touching at tolerance
                let interior = (t > 1e-5 && t < 1.0 - 1e-5) || (u > 1e-5 && u < 1.0 - 1e-5);
                if interior {
                    return true;
                }
            }
        }
    }
    false
}

/// Iteratively detect and clip self-intersecting offset sub-loops (bowties at sharp concave
/// corners or narrow channels), keeping the dominant positive-area outer loop.
fn trim_self_intersections(raw_poly: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let mut poly = dedup_loop_preserve_order(&raw_poly, 1e-6);
    let max_iters = (poly.len() * 6).max(32);

    for _ in 0..max_iters {
        let n = poly.len();
        if n < 4 {
            break;
        }
        let mut found: Option<(usize, usize, [f32; 2])> = None;
        'outer: for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = poly[j];
                let d = poly[(j + 1) % n];
                if let Some((t, u, pt)) = segment_intersection_2d(a, b, c, d) {
                    let is_crossing = (t > 1e-5 && t < 1.0 - 1e-5) || (u > 1e-5 && u < 1.0 - 1e-5);
                    if is_crossing {
                        found = Some((i, j, pt));
                        break 'outer;
                    }
                }
            }
        }

        let Some((i, j, xpt)) = found else {
            break;
        };

        // Split closed loop at X into two closed sub-loops:
        // loop1: [X, v_{i+1}, ..., v_j]
        let mut loop1 = Vec::with_capacity(j - i + 1);
        loop1.push(xpt);
        loop1.extend_from_slice(&poly[(i + 1)..=j]);
        let loop1 = dedup_loop_preserve_order(&loop1, 1e-6);

        // loop2: [X, v_{j+1}, ..., v_{n-1}, v_0, ..., v_i]
        let mut loop2 = Vec::with_capacity(n - (j - i) + 1);
        loop2.push(xpt);
        if j + 1 < n {
            loop2.extend_from_slice(&poly[(j + 1)..n]);
        }
        loop2.extend_from_slice(&poly[0..=i]);
        let loop2 = dedup_loop_preserve_order(&loop2, 1e-6);

        let a1 = signed_area_2d(&loop1);
        let a2 = signed_area_2d(&loop2);

        // Keep the positive-area outer loop (discarding negative-area bowtie ears)
        poly = if a1 >= a2 { loop1 } else { loop2 };
    }

    dedup_loop_preserve_order(&poly, 1e-5)
}

/// Self-intersection-free per-edge variable polygon offsetting (`edge_offsets_m[i] > 0` expands
/// edge `(i -> (i+1)%n)` outward; `< 0` insets inward), with beveling beyond `miter_limit` and
/// bowtie self-intersection clipping.
pub fn offset_polygon_variable(
    loop_pts: &[[f32; 2]],
    edge_offsets_m: &[f32],
    miter_limit: f32,
) -> Result<Vec<[f32; 2]>, PatternError> {
    if loop_pts.len() < 3 || edge_offsets_m.len() != loop_pts.len() {
        return Err(PatternError::InvalidGeometry {
            panel: "polygon".into(),
            reason: "offset requires >= 3 vertices and matching per-edge offset count".into(),
        });
    }
    for &d in edge_offsets_m {
        if !d.is_finite() {
            return Err(PatternError::InvalidParam {
                param: "edge_offsets_m".into(),
                reason: "offset values must be finite".into(),
            });
        }
    }

    // Ensure CCW order while keeping edge_offsets_m matched to each directed edge
    let mut pts = loop_pts.to_vec();
    let mut offs = edge_offsets_m.to_vec();
    if signed_area_2d(&pts) < 0.0 {
        let n = pts.len();
        pts.reverse();
        let mut rev_offs = vec![0.0_f32; n];
        // After reversing pts, new edge k goes from old (n-1-k) to old (n-2-k), which was old edge (n-2-k)
        for (k, slot) in rev_offs.iter_mut().enumerate() {
            let old_e = (n + n - 2 - k) % n;
            *slot = offs[old_e];
        }
        offs = rev_offs;
    }

    // Filter out zero-length edges while keeping offsets aligned
    let mut f_pts = Vec::with_capacity(pts.len());
    let mut f_offs = Vec::with_capacity(offs.len());
    let raw_n = pts.len();
    for i in 0..raw_n {
        let j = (i + 1) % raw_n;
        if dist2d(pts[i], pts[j]) > 1e-6 {
            f_pts.push(pts[i]);
            f_offs.push(offs[i]);
        }
    }
    let n = f_pts.len();
    if n < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: "polygon".into(),
            reason: "fewer than 3 distinct vertices".into(),
        });
    }

    if f_offs.iter().all(|d| d.abs() < 1e-8) {
        return Ok(clean_loop_ccw(&f_pts));
    }

    let m_lim = miter_limit.clamp(1.2, 6.0);

    // Build shifted line segment (a_i, b_i) and outward unit normal n_i for each edge
    let mut seg_a = Vec::with_capacity(n);
    let mut seg_b = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let p0 = f_pts[i];
        let p1 = f_pts[(i + 1) % n];
        let ex = p1[0] - p0[0];
        let ey = p1[1] - p0[1];
        let elen = ex.hypot(ey).max(1e-8);
        // Outward normal for CCW polygon: right-hand perpendicular (dy, -dx)
        let nx = ey / elen;
        let ny = -ex / elen;
        let d = f_offs[i];
        normals.push([nx, ny]);
        seg_a.push([p0[0] + nx * d, p0[1] + ny * d]);
        seg_b.push([p1[0] + nx * d, p1[1] + ny * d]);
    }

    let mut raw_out: Vec<[f32; 2]> = Vec::with_capacity(n * 2);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let p_curr = f_pts[i];
        let n0 = normals[prev];
        let n1 = normals[i];
        let d0 = f_offs[prev];
        let d1 = f_offs[i];

        let e0 = [p_curr[0] - f_pts[prev][0], p_curr[1] - f_pts[prev][1]];
        let e1 = [f_pts[(i + 1) % n][0] - p_curr[0], f_pts[(i + 1) % n][1] - p_curr[1]];
        let cross = e0[0] * e1[1] - e0[1] * e1[0];

        if let Some(q) = line_intersection_2d(seg_a[prev], seg_b[prev], seg_a[i], seg_b[i]) {
            let d_avg = 0.5 * (d0 + d1);
            let is_outer_spike = (d_avg > 0.0 && cross > 0.0) || (d_avg < 0.0 && cross < 0.0);
            let d_max = d0.abs().max(d1.abs()).max(1e-6);
            if is_outer_spike && dist2d(q, p_curr) > m_lim * d_max {
                // Bevel sharp convex spike at miter_limit * d_max along outward bisector
                let bx = n0[0] + n1[0];
                let by = n0[1] + n1[1];
                let blen = bx.hypot(by);
                if blen > 1e-6 {
                    let sign = if d_avg >= 0.0 { 1.0 } else { -1.0 };
                    let b_hat = [sign * bx / blen, sign * by / blen];
                    let cap_pt = [
                        p_curr[0] + b_hat[0] * (m_lim * d_max),
                        p_curr[1] + b_hat[1] * (m_lim * d_max),
                    ];
                    let cap_end = [cap_pt[0] - b_hat[1], cap_pt[1] + b_hat[0]];
                    let q0 = line_intersection_2d(seg_a[prev], seg_b[prev], cap_pt, cap_end)
                        .unwrap_or(seg_b[prev]);
                    let q1 = line_intersection_2d(seg_a[i], seg_b[i], cap_pt, cap_end)
                        .unwrap_or(seg_a[i]);
                    raw_out.push(q0);
                    raw_out.push(q1);
                } else {
                    raw_out.push(seg_b[prev]);
                    raw_out.push(seg_a[i]);
                }
            } else {
                raw_out.push(q);
            }
        } else {
            // Nearly parallel edges: connect shifted endpoints cleanly
            raw_out.push(seg_b[prev]);
            if dist2d(seg_b[prev], seg_a[i]) > 1e-5 {
                raw_out.push(seg_a[i]);
            }
        }
    }

    let trimmed = trim_self_intersections(raw_out);
    if trimmed.len() < 3 || signed_area_2d(&trimmed) <= 1e-9 {
        return Err(PatternError::InvalidParam {
            param: "offset_m".into(),
            reason: "offset collapsed polygon to zero or negative area".into(),
        });
    }
    Ok(trimmed)
}

/// Self-intersection-free miter-limited polygon offsetting (`offset_m > 0` expands outward, `< 0` insets inward).
pub fn offset_polygon_miter(
    loop_pts: &[[f32; 2]],
    offset_m: f32,
    miter_limit: f32,
) -> Result<Vec<[f32; 2]>, PatternError> {
    if !offset_m.is_finite() {
        return Err(PatternError::InvalidParam {
            param: "offset_m".into(),
            reason: "must be finite".into(),
        });
    }
    let pts = clean_loop_ccw(loop_pts);
    let n = pts.len();
    if n < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: "polygon".into(),
            reason: "fewer than 3 distinct vertices".into(),
        });
    }
    if offset_m.abs() < 1e-8 {
        return Ok(pts);
    }
    offset_polygon_variable(&pts, &vec![offset_m; n], miter_limit)
}

/// Marvelous Designer "Offset as Internal Line": inset the outer contour by `inward_offset_m`
/// and append it as a closed `InternalLine` (used for stitch lines, topstitching, or seam guides).
pub fn offset_as_internal_line(
    panel: &PanelSpecV2,
    line_id: &str,
    inward_offset_m: f32,
    fold_angle_deg: Option<f32>,
    fold_strength: f32,
) -> Result<PanelSpecV2, PatternError> {
    if !inward_offset_m.is_finite() || inward_offset_m <= 1e-4 {
        return Err(PatternError::InvalidParam {
            param: "inward_offset_m".into(),
            reason: "must be > 0.1 mm".into(),
        });
    }
    let mut inset = offset_polygon_miter(&panel.outer_loop, -inward_offset_m, 3.0)?;
    if let Some(&first) = inset.first() {
        inset.push(first);
    }
    let mut out = panel.clone();
    out.internal_lines.push(InternalLine {
        id: line_id.into(),
        points_2d: inset,
        fold_angle_deg,
        fold_strength,
    });
    Ok(out)
}

/// Non-destructively set uniform default seam allowance (`allowance_m`) and populate `panel.cut_loop`
/// via self-intersection-clipped offsetting while keeping `panel.outer_loop` (Sew Line) invariant.
pub fn add_seam_allowance(panel: &PanelSpecV2, allowance_m: f32) -> Result<PanelSpecV2, PatternError> {
    if !allowance_m.is_finite() || allowance_m < 0.0 {
        return Err(PatternError::InvalidParam {
            param: "allowance_m".into(),
            reason: "must be >= 0".into(),
        });
    }
    let mut out = panel.clone();
    out.seam_allowance_default_mm = allowance_m * 1000.0;
    out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    Ok(out)
}

/// Non-destructively set a per-edge seam allowance in millimeters on `edge_name` (promoting the
/// panel to B-Rep if needed) and recompute `panel.cut_loop` without mutating `panel.outer_loop`.
pub fn set_edge_seam_allowance(
    panel: &PanelSpecV2,
    edge_name: &str,
    allowance_mm: f32,
) -> Result<PanelSpecV2, PatternError> {
    if !allowance_mm.is_finite() || allowance_mm < 0.0 {
        return Err(PatternError::InvalidParam {
            param: "allowance_mm".into(),
            reason: "must be finite and >= 0".into(),
        });
    }
    let mut out = promote_panel_to_brep(panel);
    let mut matched = false;
    for ce in &mut out.curve_edges {
        if ce.name == edge_name || ce.id == edge_name {
            ce.seam_allowance_mm = allowance_mm;
            matched = true;
        }
    }
    if !matched {
        return Err(PatternError::UnknownEdge {
            panel: panel.id.clone(),
            edge: edge_name.into(),
        });
    }
    out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    Ok(out)
}

/// Output of Marvelous Designer "Cut" / "Cut & Sew".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutAndSewResult {
    pub panel_a: PanelSpecV2,
    pub panel_b: PanelSpecV2,
    pub seam: Option<SeamSpecV2>,
}

/// Clip an open polyline against a closed CCW polygon, returning sub-polylines inside `poly`.
fn clip_polyline_to_polygon(pts: &[[f32; 2]], poly: &[[f32; 2]]) -> Vec<Vec<[f32; 2]>> {
    if pts.len() < 2 || poly.len() < 3 {
        return Vec::new();
    }
    let m = poly.len();
    let mut chains: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut current: Vec<[f32; 2]> = Vec::new();

    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        if dist2d(a, b) < 1e-7 {
            continue;
        }
        let mut ts: Vec<f32> = vec![0.0, 1.0];
        for i in 0..m {
            let c = poly[i];
            let d = poly[(i + 1) % m];
            if let Some((t, _, _)) = segment_intersection_2d(a, b, c, d) {
                ts.push(t);
            }
        }
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let mut uniq_ts: Vec<f32> = Vec::with_capacity(ts.len());
        for t in ts {
            if uniq_ts.last().is_none_or(|&prev| (t - prev).abs() > 1e-5) {
                uniq_ts.push(t);
            }
        }

        for pair in uniq_ts.windows(2) {
            let t0 = pair[0];
            let t1 = pair[1];
            let tm = 0.5 * (t0 + t1);
            let pm = [a[0] + tm * (b[0] - a[0]), a[1] + tm * (b[1] - a[1])];
            if point_in_poly_2d(pm, poly) {
                let p0 = [a[0] + t0 * (b[0] - a[0]), a[1] + t0 * (b[1] - a[1])];
                let p1 = [a[0] + t1 * (b[0] - a[0]), a[1] + t1 * (b[1] - a[1])];
                if current.is_empty() {
                    current.push(p0);
                    current.push(p1);
                } else if dist2d(*current.last().unwrap(), p0) <= 1e-4 {
                    if dist2d(*current.last().unwrap(), p1) > 1e-6 {
                        current.push(p1);
                    }
                } else {
                    if current.len() >= 2 {
                        chains.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    current.push(p0);
                    current.push(p1);
                }
            } else if current.len() >= 2 {
                chains.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
    }
    if current.len() >= 2 {
        chains.push(current);
    }
    chains
}

/// Evaluate point at continuous boundary parameter `bs in [0, n)` on closed loop `poly`.
fn eval_boundary_s(poly: &[[f32; 2]], bs: f32) -> [f32; 2] {
    let n = poly.len();
    let wrapped = bs.rem_euclid(n as f32);
    let idx = (wrapped.floor() as usize) % n;
    let t = (wrapped - idx as f32).clamp(0.0, 1.0);
    let a = poly[idx];
    let b = poly[(idx + 1) % n];
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

/// Evaluate point at continuous polyline parameter `ps = seg_idx + seg_t`.
fn eval_polyline_s(poly: &[[f32; 2]], ps: f32) -> [f32; 2] {
    let max_seg = (poly.len() - 1) as f32;
    let clamped = ps.clamp(0.0, max_seg);
    let seg = (clamped.floor() as usize).min(poly.len() - 2);
    let t = (clamped - seg as f32).clamp(0.0, 1.0);
    let a = poly[seg];
    let b = poly[seg + 1];
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

/// Cyclic forward CCW distance from `s0` to `s1` on `[0, n)`.
#[inline]
fn cyclic_dist(s0: f32, s1: f32, n: f32) -> f32 {
    let mut d = (s1 - s0).rem_euclid(n);
    if d < 1e-6 {
        d = 0.0;
    }
    d
}

/// Topology-preserving Cut / Cut-and-Sew along an arbitrary multi-segment polyline (`polyline`),
/// preserving surviving `named_edges` (splitting intersected edges into `<name>_a`/`<name>_b`),
/// clipping `notches`, `internal_lines`, `holes`, and `zones`, and returning a complete `TopologyRemapReport`.
pub fn cut_panel_by_polyline_with_remap(
    panel: &PanelSpecV2,
    polyline: &[[f32; 2]],
    id_a: &str,
    id_b: &str,
    seam_id: &str,
    sew: bool,
) -> Result<(PanelSpecV2, PanelSpecV2, Option<SeamSpecV2>, TopologyRemapReport), PatternError> {
    if polyline.len() < 2 {
        return Err(PatternError::InvalidParam {
            param: "polyline".into(),
            reason: "cut polyline requires at least 2 points".into(),
        });
    }
    let n = panel.outer_loop.len();
    if n < 3 || signed_area_2d(&panel.outer_loop) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "panel outer_loop must be a valid CCW polygon with >= 3 vertices".into(),
        });
    }

    // Slightly extend endpoints (0.1 mm) so polylines starting/ending exactly on the boundary register hits
    let mut ext_poly = polyline.to_vec();
    {
        let d0 = dist2d(ext_poly[0], ext_poly[1]);
        if d0 > 1e-7 {
            let ux = (ext_poly[0][0] - ext_poly[1][0]) / d0;
            let uy = (ext_poly[0][1] - ext_poly[1][1]) / d0;
            ext_poly[0] = [ext_poly[0][0] + ux * 1e-4, ext_poly[0][1] + uy * 1e-4];
        }
        let k = ext_poly.len();
        let d1 = dist2d(ext_poly[k - 2], ext_poly[k - 1]);
        if d1 > 1e-7 {
            let ux = (ext_poly[k - 1][0] - ext_poly[k - 2][0]) / d1;
            let uy = (ext_poly[k - 1][1] - ext_poly[k - 2][1]) / d1;
            ext_poly[k - 1] = [ext_poly[k - 1][0] + ux * 1e-4, ext_poly[k - 1][1] + uy * 1e-4];
        }
    }

    // Collect all boundary-polyline intersections
    #[derive(Clone, Copy)]
    struct Hit {
        poly_s: f32,
        bound_s: f32,
        pt: [f32; 2],
    }

    let mut raw_hits: Vec<Hit> = Vec::new();
    for seg_i in 0..(ext_poly.len() - 1) {
        let a = ext_poly[seg_i];
        let b = ext_poly[seg_i + 1];
        for e_i in 0..n {
            let c = panel.outer_loop[e_i];
            let d = panel.outer_loop[(e_i + 1) % n];
            if let Some((t_ab, t_cd, pt)) = segment_intersection_2d(a, b, c, d) {
                raw_hits.push(Hit {
                    poly_s: seg_i as f32 + t_ab,
                    bound_s: (e_i as f32 + t_cd).rem_euclid(n as f32),
                    pt,
                });
            }
        }
    }
    raw_hits.sort_by(|x, y| x.poly_s.partial_cmp(&y.poly_s).unwrap_or(std::cmp::Ordering::Equal));

    let mut hits: Vec<Hit> = Vec::new();
    for h in raw_hits {
        if hits.last().is_none_or(|prev| dist2d(prev.pt, h.pt) > 2e-5) {
            hits.push(h);
        }
    }

    if hits.len() < 2 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "cut polyline did not intersect panel boundary at two points".into(),
        });
    }

    // Pick the longest interior span between consecutive hits whose midpoint lies inside the panel
    let mut best_pair: Option<(Hit, Hit, f32)> = None;
    for w in hits.windows(2) {
        let h0 = w[0];
        let h1 = w[1];
        let mid_pt = eval_polyline_s(&ext_poly, 0.5 * (h0.poly_s + h1.poly_s));
        if point_in_poly_2d(mid_pt, &panel.outer_loop) {
            let span_len = dist2d(h0.pt, h1.pt);
            if best_pair.is_none_or(|(_, _, bl)| span_len > bl) {
                best_pair = Some((h0, h1, span_len));
            }
        }
    }
    let Some((h0, h1, _)) = best_pair else {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "cut polyline did not cross panel interior".into(),
        });
    };

    // Extract interior cut polyline points from h0 to h1
    let mut cut_pts: Vec<[f32; 2]> = vec![h0.pt];
    let first_interior_v = (h0.poly_s.floor() as usize) + 1;
    let last_interior_v = h1.poly_s.ceil() as usize;
    let end_v = last_interior_v.min(ext_poly.len());
    if first_interior_v < end_v {
        for &p in &ext_poly[first_interior_v..end_v] {
            if dist2d(*cut_pts.last().unwrap(), p) > 1e-5 && dist2d(p, h1.pt) > 1e-5 {
                cut_pts.push(p);
            }
        }
    }
    cut_pts.push(h1.pt);

    // Build a half-panel loop + exact boundary_s -> vertex_index table
    struct HalfBuild {
        loop_pts: Vec<[f32; 2]>,
        /// Ordered samples `(bound_s, vertex_idx)` along the kept original boundary arc
        bound_samples: Vec<(f32, usize)>,
        cut_chain: Vec<usize>,
        start_bs: f32,
        end_bs: f32,
    }

    let build_half = |start_bs: f32, end_bs: f32, closing_cut: &[[f32; 2]]| -> HalfBuild {
        let nf = n as f32;
        let span = cyclic_dist(start_bs, end_bs, nf);
        let mut loop_pts: Vec<[f32; 2]> = Vec::new();
        let mut bound_samples: Vec<(f32, usize)> = Vec::new();

        let push_pt = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
            if let Some(&last) = pts.last()
                && dist2d(last, p) <= 1e-6
            {
                return pts.len() - 1;
            }
            let idx = pts.len();
            pts.push(p);
            idx
        };

        // Start point on original boundary
        let p_start = eval_boundary_s(&panel.outer_loop, start_bs);
        let start_idx = push_pt(&mut loop_pts, p_start);
        bound_samples.push((start_bs, start_idx));

        // Original vertices strictly inside (start_bs, end_bs) in CCW cyclic order
        let mut interior_verts: Vec<(f32, usize)> = Vec::new();
        for v in 0..n {
            let d = cyclic_dist(start_bs, v as f32, nf);
            if d > 1e-5 && d < span - 1e-5 {
                interior_verts.push((d, v));
            }
        }
        interior_verts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (_, v) in interior_verts {
            let idx = push_pt(&mut loop_pts, panel.outer_loop[v]);
            bound_samples.push((v as f32, idx));
        }

        // End point on original boundary
        let p_end = eval_boundary_s(&panel.outer_loop, end_bs);
        let end_idx = push_pt(&mut loop_pts, p_end);
        bound_samples.push((end_bs, end_idx));

        // Closing cut polyline runs from end_bs -> ... -> start_bs
        let mut cut_chain: Vec<usize> = vec![end_idx];
        if closing_cut.len() > 2 {
            for &cp in &closing_cut[1..closing_cut.len() - 1] {
                let idx = push_pt(&mut loop_pts, cp);
                if cut_chain.last().copied() != Some(idx) {
                    cut_chain.push(idx);
                }
            }
        }
        if cut_chain.last().copied() != Some(start_idx) {
            cut_chain.push(start_idx);
        }

        HalfBuild {
            loop_pts,
            bound_samples,
            cut_chain,
            start_bs,
            end_bs,
        }
    };

    // Panel A = left side of cut_pts (CCW original boundary h1 -> h0, closed forward h0 -> h1)
    let half_a = build_half(h1.bound_s, h0.bound_s, &cut_pts);
    // Panel B = right side of cut_pts (CCW original boundary h0 -> h1, closed reversed h1 -> h0)
    let cut_rev: Vec<[f32; 2]> = cut_pts.iter().rev().copied().collect();
    let half_b = build_half(h0.bound_s, h1.bound_s, &cut_rev);

    if half_a.loop_pts.len() < 3
        || half_b.loop_pts.len() < 3
        || signed_area_2d(&half_a.loop_pts) <= 1e-8
        || signed_area_2d(&half_b.loop_pts) <= 1e-8
    {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "cut polyline did not split panel into two non-empty CCW regions".into(),
        });
    }

    // Project each original NamedEdge onto HalfBuild A and B with exact [old_t0, old_t1] spans
    let project_edge_to_half = |ne: &NamedEdge, half: &HalfBuild| -> Vec<(Vec<usize>, f32, f32)> {
        if ne.vertex_indices.len() < 2 {
            return Vec::new();
        }
        let nf = n as f32;
        let half_span = cyclic_dist(half.start_bs, half.end_bs, nf);

        // Compute arc length of each sub-segment of `ne`
        let seg_lens: Vec<f32> = ne
            .vertex_indices
            .windows(2)
            .map(|w| dist2d(panel.outer_loop[w[0]], panel.outer_loop[w[1]]))
            .collect();
        let total_len: f32 = seg_lens.iter().sum::<f32>().max(1e-8);

        // Build cumulative normalized u per vertex in ne
        let mut cum_u = Vec::with_capacity(ne.vertex_indices.len());
        let mut acc = 0.0_f32;
        cum_u.push(0.0_f32);
        for &l in &seg_lens {
            acc += l;
            cum_u.push((acc / total_len).clamp(0.0, 1.0));
        }

        // Helper: find vertex index in `half.bound_samples` nearest to a given `bound_s`
        let lookup_idx = |bs: f32| -> Option<usize> {
            let target_d = cyclic_dist(half.start_bs, bs, nf);
            half.bound_samples
                .iter()
                .min_by(|a, b| {
                    let da = (cyclic_dist(half.start_bs, a.0, nf) - target_d).abs();
                    let db = (cyclic_dist(half.start_bs, b.0, nf) - target_d).abs();
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .and_then(|&(s, idx)| {
                    if (cyclic_dist(half.start_bs, s, nf) - target_d).abs() < 2e-3 {
                        Some(idx)
                    } else {
                        None
                    }
                })
        };

        // For each directed segment (v0 -> v1) of `ne`, intersect its [0, 1] range with half's [0, half_span]
        let mut pieces: Vec<(Vec<usize>, f32, f32)> = Vec::new();
        for (seg_k, w) in ne.vertex_indices.windows(2).enumerate() {
            let v0 = w[0];
            let v1 = w[1];
            // Only standard CCW boundary segments v1 == (v0 + 1) % n
            if v1 != (v0 + 1) % n {
                continue;
            }
            let u0 = cum_u[seg_k];
            let u1 = cum_u[seg_k + 1];
            // Sample segment in [0, 1] by splitting at any boundary hit falling strictly inside [v0, v0+1]
            let mut cuts_t: Vec<f32> = vec![0.0, 1.0];
            for bs_hit in [half.start_bs, half.end_bs] {
                let d_from_v0 = (bs_hit - v0 as f32).rem_euclid(nf);
                if d_from_v0 > 1e-5 && d_from_v0 < 1.0 - 1e-5 {
                    cuts_t.push(d_from_v0);
                }
            }
            cuts_t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            for tp in cuts_t.windows(2) {
                let t_lo = tp[0];
                let t_hi = tp[1];
                if t_hi - t_lo < 1e-5 {
                    continue;
                }
                let bs_mid = (v0 as f32 + 0.5 * (t_lo + t_hi)).rem_euclid(nf);
                let d_mid = cyclic_dist(half.start_bs, bs_mid, nf);
                if d_mid > 1e-6 && d_mid < half_span - 1e-6 {
                    let bs_a = (v0 as f32 + t_lo).rem_euclid(nf);
                    let bs_b = (v0 as f32 + t_hi).rem_euclid(nf);
                    if let (Some(ia), Some(ib)) = (lookup_idx(bs_a), lookup_idx(bs_b))
                        && ia != ib
                    {
                        let seg_u0 = u0 + t_lo * (u1 - u0);
                        let seg_u1 = u0 + t_hi * (u1 - u0);
                        if let Some(last) = pieces.last_mut()
                            && last.0.last().copied() == Some(ia)
                            && (last.2 - seg_u0).abs() < 1e-3
                        {
                            last.0.push(ib);
                            last.2 = seg_u1;
                        } else {
                            pieces.push((vec![ia, ib], seg_u0, seg_u1));
                        }
                    }
                }
            }
        }
        pieces
    };

    let mut edges_a: Vec<NamedEdge> = Vec::new();
    let mut edges_b: Vec<NamedEdge> = Vec::new();
    let mut report = TopologyRemapReport {
        op: "cut_panel_by_polyline".into(),
        ..Default::default()
    };

    if panel.named_edges.is_empty() {
        // Auto-name non-cut perimeter segments if input panel had no named_edges
        for (half, edges) in [(&half_a, &mut edges_a), (&half_b, &mut edges_b)] {
            let m = half.loop_pts.len();
            let cut_set: HashSet<(usize, usize)> = half
                .cut_chain
                .windows(2)
                .map(|w| (w[0], w[1]))
                .collect();
            for i in 0..m {
                let j = (i + 1) % m;
                if !cut_set.contains(&(i, j)) {
                    edges.push(NamedEdge {
                        name: format!("edge_{i}"),
                        vertex_indices: vec![i, j],
                    });
                }
            }
        }
    } else {
        for ne in &panel.named_edges {
            let pa = project_edge_to_half(ne, &half_a);
            let pb = project_edge_to_half(ne, &half_b);
            let is_split = !pa.is_empty() && !pb.is_empty();

            for (k, (chain, u0, u1)) in pa.iter().enumerate() {
                let name = if !is_split && pa.len() == 1 {
                    ne.name.clone()
                } else if pa.len() == 1 {
                    format!("{}_a", ne.name)
                } else {
                    format!("{}_a{}", ne.name, k + 1)
                };
                edges_a.push(NamedEdge {
                    name: name.clone(),
                    vertex_indices: chain.clone(),
                });
                report.remapped_edges.push(EdgeRemapEntry {
                    old_panel: panel.id.clone(),
                    old_edge: ne.name.clone(),
                    old_t0: *u0,
                    old_t1: *u1,
                    new_panel: id_a.into(),
                    new_edge: name,
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                });
            }

            for (k, (chain, u0, u1)) in pb.iter().enumerate() {
                let name = if !is_split && pb.len() == 1 {
                    ne.name.clone()
                } else if pb.len() == 1 {
                    format!("{}_b", ne.name)
                } else {
                    format!("{}_b{}", ne.name, k + 1)
                };
                edges_b.push(NamedEdge {
                    name: name.clone(),
                    vertex_indices: chain.clone(),
                });
                report.remapped_edges.push(EdgeRemapEntry {
                    old_panel: panel.id.clone(),
                    old_edge: ne.name.clone(),
                    old_t0: *u0,
                    old_t1: *u1,
                    new_panel: id_b.into(),
                    new_edge: name,
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                });
            }
        }
    }

    // Add shared cut edge on both sub-panels
    edges_a.insert(
        0,
        NamedEdge {
            name: "cut_edge".into(),
            vertex_indices: half_a.cut_chain.clone(),
        },
    );
    edges_b.insert(
        0,
        NamedEdge {
            name: "cut_edge".into(),
            vertex_indices: half_b.cut_chain.clone(),
        },
    );

    // Remap notches to panel_a / panel_b
    let mut notches_a: Vec<NotchSpec> = Vec::new();
    let mut notches_b: Vec<NotchSpec> = Vec::new();
    for nc in &panel.notches {
        if let Some(entry) = report.remapped_edges.iter().find(|e| {
            e.old_edge == nc.edge && nc.u >= e.old_t0 - 1e-3 && nc.u <= e.old_t1 + 1e-3
        }) {
            let span = (entry.old_t1 - entry.old_t0).max(1e-6);
            let mut nu = ((nc.u - entry.old_t0) / span).clamp(0.0, 1.0);
            if entry.reversed {
                nu = 1.0 - nu;
            }
            let mapped = NotchSpec {
                id: nc.id.clone(),
                edge: entry.new_edge.clone(),
                u: nu,
                depth_mm: nc.depth_mm,
                width_mm: nc.width_mm,
                count: nc.count,
                shape: nc.shape,
            };
            if entry.new_panel == id_a {
                notches_a.push(mapped);
            } else {
                notches_b.push(mapped);
            }
        }
    }

    let build_sub_panel = |new_id: &str,
                           new_loop: Vec<[f32; 2]>,
                           edges: Vec<NamedEdge>,
                           notches: Vec<NotchSpec>|
     -> Result<PanelSpecV2, PatternError> {
        let holes: Vec<Vec<[f32; 2]>> = panel
            .holes
            .iter()
            .filter(|h| !h.is_empty() && h.iter().all(|&pt| point_in_poly_2d(pt, &new_loop)))
            .cloned()
            .collect();

        let mut internal_lines: Vec<InternalLine> = Vec::new();
        for il in &panel.internal_lines {
            let clipped = clip_polyline_to_polygon(&il.points_2d, &new_loop);
            for (k, pts) in clipped.into_iter().enumerate() {
                let id = if k == 0 {
                    il.id.clone()
                } else {
                    format!("{}_{k}", il.id)
                };
                internal_lines.push(InternalLine {
                    id,
                    points_2d: pts,
                    fold_angle_deg: il.fold_angle_deg,
                    fold_strength: il.fold_strength,
                });
            }
        }

        let zones: Vec<LocalZone> = panel
            .zones
            .iter()
            .filter(|z| z.polygon_2d.iter().any(|&pt| point_in_poly_2d(pt, &new_loop)))
            .cloned()
            .collect();

        let mut sub = PanelSpecV2 {
            id: new_id.into(),
            fabric: panel.fabric.clone(),
            layer: panel.layer,
            grain_deg: panel.grain_deg,
            particle_distance_mm: panel.particle_distance_mm,
            mesh_mode: panel.mesh_mode,
            outer_loop: new_loop,
            named_edges: edges,
            holes,
            internal_lines,
            zones,
            local_refinements: panel.local_refinements.clone(),
            arrange: panel.arrange.clone(),
            notches,
            seam_allowance_default_mm: panel.seam_allowance_default_mm,
            ..Default::default()
        };
        if sub.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
            sub.cut_loop = compute_non_destructive_cut_loop(&sub)?;
        }
        Ok(sub)
    };

    let panel_a = build_sub_panel(id_a, half_a.loop_pts, edges_a, notches_a)?;
    let panel_b = build_sub_panel(id_b, half_b.loop_pts, edges_b, notches_b)?;

    let seam = if sew {
        Some(SeamSpecV2 {
            id: seam_id.into(),
            side_m: vec![EdgeRef::boundary(id_a, "cut_edge", 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary(id_b, "cut_edge", 0.0, 1.0)],
            reverse: ReverseMode::Reversed,
            anchors: vec![],
            seam_type: SeamType::Flat,
            fold_angle_deg: 180.0,
            fold_strength: 50.0,
            tension: None,
            sublayer: SublayerOrder::Auto,
            tape: None,
            weld: true,
            add_bend_across_weld: true,
            compliance: 1e-5,
            ..Default::default()
        })
    } else {
        None
    };

    Ok((panel_a, panel_b, seam, report))
}

/// Cut / Cut-and-Sew along an arbitrary multi-segment polyline (returns `CutAndSewResult`).
pub fn cut_panel_by_polyline(
    panel: &PanelSpecV2,
    polyline: &[[f32; 2]],
    id_a: &str,
    id_b: &str,
    seam_id: &str,
    sew: bool,
) -> Result<CutAndSewResult, PatternError> {
    let (panel_a, panel_b, seam, _) =
        cut_panel_by_polyline_with_remap(panel, polyline, id_a, id_b, seam_id, sew)?;
    Ok(CutAndSewResult {
        panel_a,
        panel_b,
        seam,
    })
}

/// Topology-preserving Cut / Cut-and-Sew along infinite line `(p0, p1)`, returning both sub-panels,
/// optional `SeamSpecV2`, and `TopologyRemapReport`.
pub fn cut_panel_by_line_with_remap(
    panel: &PanelSpecV2,
    p0: [f32; 2],
    p1: [f32; 2],
    id_a: &str,
    id_b: &str,
    seam_id: &str,
    sew: bool,
) -> Result<(PanelSpecV2, PanelSpecV2, Option<SeamSpecV2>, TopologyRemapReport), PatternError> {
    let dir = [p1[0] - p0[0], p1[1] - p0[1]];
    let len = dir[0].hypot(dir[1]);
    if len < 1e-6 {
        return Err(PatternError::InvalidParam {
            param: "cut_line".into(),
            reason: "cut line endpoints coincide".into(),
        });
    }
    if panel.outer_loop.len() < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "panel outer_loop has fewer than 3 vertices".into(),
        });
    }
    let min_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let diag = (max_x - min_x).hypot(max_y - min_y).max(1.0);
    let ux = dir[0] / len;
    let uy = dir[1] / len;
    let ext = 10.0 * diag + len;
    let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let q0 = [mid[0] - ux * ext, mid[1] - uy * ext];
    let q1 = [mid[0] + ux * ext, mid[1] + uy * ext];

    let (panel_a, panel_b, seam, mut report) =
        cut_panel_by_polyline_with_remap(panel, &[q0, q1], id_a, id_b, seam_id, sew)?;
    report.op = "cut_panel_by_line".into();
    Ok((panel_a, panel_b, seam, report))
}

/// Marvelous Designer "Cut" / "Cut & Sew": slice a panel along infinite line `(p0, p1)`
/// into two valid CCW sub-panels, preserving surviving named edges and optionally generating
/// an exact M:N `SeamSpecV2` joining them.
pub fn cut_panel_by_line(
    panel: &PanelSpecV2,
    p0: [f32; 2],
    p1: [f32; 2],
    id_a: &str,
    id_b: &str,
    seam_id: &str,
    sew: bool,
) -> Result<CutAndSewResult, PatternError> {
    let (panel_a, panel_b, seam, _) =
        cut_panel_by_line_with_remap(panel, p0, p1, id_a, id_b, seam_id, sew)?;
    Ok(CutAndSewResult {
        panel_a,
        panel_b,
        seam,
    })
}

/// Topology-preserving Marvelous Designer "Merge": rigidly align `panel_b`'s `edge_b` onto
/// `panel_a`'s `edge_a`, splice both loops into a unified CCW panel while preserving all
/// non-merged `named_edges`, `notches`, `internal_lines`, `holes`, and `zones`, and emit a `TopologyRemapReport`.
pub fn merge_panels_along_edge_with_remap(
    panel_a: &PanelSpecV2,
    edge_a: &str,
    panel_b: &PanelSpecV2,
    edge_b: &str,
    merged_id: &str,
) -> Result<(PanelSpecV2, TopologyRemapReport), PatternError> {
    let (idx_a, pts_a) = extract_named_edge_points(panel_a, edge_a)?;
    let (idx_b, pts_b) = extract_named_edge_points(panel_b, edge_b)?;

    let a0 = pts_a[0];
    let a1 = *pts_a.last().unwrap();
    let b0 = *pts_b.last().unwrap();
    let b1 = pts_b[0];

    let va = [a1[0] - a0[0], a1[1] - a0[1]];
    let vb = [b1[0] - b0[0], b1[1] - b0[1]];
    let ang_a = va[1].atan2(va[0]);
    let ang_b = vb[1].atan2(vb[0]);
    let d_ang = ang_a - ang_b;
    let (sin_d, cos_d) = d_ang.sin_cos();

    let xform = |p: [f32; 2]| -> [f32; 2] {
        let rx = p[0] - b0[0];
        let ry = p[1] - b0[1];
        [
            a0[0] + rx * cos_d - ry * sin_d,
            a0[1] + rx * sin_d + ry * cos_d,
        ]
    };

    let na = panel_a.outer_loop.len();
    let nb = panel_b.outer_loop.len();
    let mut merged: Vec<[f32; 2]> = Vec::with_capacity(na + nb);
    let mut a_map: HashMap<usize, usize> = HashMap::with_capacity(na);
    let mut b_map: HashMap<usize, usize> = HashMap::with_capacity(nb);

    let push_pt = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
        if let Some(&last) = pts.last()
            && dist2d(last, p) <= 1e-5
        {
            return pts.len() - 1;
        }
        if pts.len() >= 2 && dist2d(pts[0], p) <= 1e-5 {
            return 0;
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    // Walk outer_loop of A from a_end -> ... -> a_start (skipping interior of edge_a)
    let a_start = idx_a[0];
    let a_end = *idx_a.last().unwrap();
    let mut cur = a_end;
    for _ in 0..na {
        let ni = push_pt(&mut merged, panel_a.outer_loop[cur]);
        a_map.insert(cur, ni);
        if cur == a_start {
            break;
        }
        cur = (cur + 1) % na;
    }

    // Align B's shared edge endpoints onto A's endpoints
    let b_start = idx_b[0];
    let b_end = *idx_b.last().unwrap();
    b_map.insert(b_end, a_map[&a_start]);
    b_map.insert(b_start, a_map[&a_end]);

    // Walk outer_loop of B from (b_end + 1) % nb -> ... -> b_start (exclusive)
    cur = (b_end + 1) % nb;
    for _ in 0..nb {
        if cur == b_start {
            break;
        }
        let ni = push_pt(&mut merged, xform(panel_b.outer_loop[cur]));
        b_map.insert(cur, ni);
        cur = (cur + 1) % nb;
    }

    if merged.len() < 3 || signed_area_2d(&merged) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: merged_id.into(),
            reason: "merged loop collapsed".into(),
        });
    }

    let mut report = TopologyRemapReport {
        op: "merge_panels_along_edge".into(),
        removed_edges: vec![
            (panel_a.id.clone(), edge_a.into()),
            (panel_b.id.clone(), edge_b.into()),
        ],
        ..Default::default()
    };

    let mut named_edges: Vec<NamedEdge> = Vec::new();
    let mut used_names: HashSet<String> = HashSet::new();

    // Preserve all surviving named_edges from panel_a
    for ne in &panel_a.named_edges {
        if ne.name == edge_a {
            continue;
        }
        let mut chain: Vec<usize> = ne
            .vertex_indices
            .iter()
            .filter_map(|v| a_map.get(v).copied())
            .collect();
        chain.dedup();
        if chain.len() >= 2 {
            used_names.insert(ne.name.clone());
            named_edges.push(NamedEdge {
                name: ne.name.clone(),
                vertex_indices: chain,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel_a.id.clone(),
                old_edge: ne.name.clone(),
                old_t0: 0.0,
                old_t1: 1.0,
                new_panel: merged_id.into(),
                new_edge: ne.name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
        }
    }

    // Preserve all surviving named_edges from panel_b (disambiguating only on name collision)
    let mut b_edge_name_map: HashMap<String, String> = HashMap::new();
    for ne in &panel_b.named_edges {
        if ne.name == edge_b {
            continue;
        }
        let mut chain: Vec<usize> = ne
            .vertex_indices
            .iter()
            .filter_map(|v| b_map.get(v).copied())
            .collect();
        chain.dedup();
        if chain.len() >= 2 {
            let out_name = if used_names.contains(&ne.name) {
                format!("{}_{}", panel_b.id, ne.name)
            } else {
                ne.name.clone()
            };
            used_names.insert(out_name.clone());
            b_edge_name_map.insert(ne.name.clone(), out_name.clone());
            named_edges.push(NamedEdge {
                name: out_name.clone(),
                vertex_indices: chain,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel_b.id.clone(),
                old_edge: ne.name.clone(),
                old_t0: 0.0,
                old_t1: 1.0,
                new_panel: merged_id.into(),
                new_edge: out_name,
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
        }
    }

    // Preserve notches from both panels (excluding merged seam edges)
    let mut notches: Vec<NotchSpec> = panel_a
        .notches
        .iter()
        .filter(|n| n.edge != edge_a)
        .cloned()
        .collect();
    for n in &panel_b.notches {
        if n.edge == edge_b {
            continue;
        }
        if let Some(new_edge) = b_edge_name_map.get(&n.edge) {
            notches.push(NotchSpec {
                id: n.id.clone(),
                edge: new_edge.clone(),
                u: n.u,
                depth_mm: n.depth_mm,
                width_mm: n.width_mm,
                count: n.count,
                shape: n.shape,
            });
        }
    }

    // Preserve internal lines from both panels
    let mut internal_lines = panel_a.internal_lines.clone();
    let existing_il_ids: HashSet<String> = internal_lines.iter().map(|l| l.id.clone()).collect();
    for il in &panel_b.internal_lines {
        let id = if existing_il_ids.contains(&il.id) {
            format!("{}_{}", panel_b.id, il.id)
        } else {
            il.id.clone()
        };
        internal_lines.push(InternalLine {
            id,
            points_2d: il.points_2d.iter().map(|&p| xform(p)).collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        });
    }

    let zones: Vec<LocalZone> = panel_a
        .zones
        .iter()
        .cloned()
        .chain(panel_b.zones.iter().map(|z| LocalZone {
            polygon_2d: z.polygon_2d.iter().map(|&p| xform(p)).collect(),
            ..z.clone()
        }))
        .collect();

    let mut out = PanelSpecV2 {
        id: merged_id.into(),
        fabric: panel_a.fabric.clone(),
        layer: panel_a.layer,
        grain_deg: panel_a.grain_deg,
        particle_distance_mm: panel_a.particle_distance_mm.min(panel_b.particle_distance_mm),
        mesh_mode: panel_a.mesh_mode,
        outer_loop: merged,
        named_edges,
        holes: panel_a
            .holes
            .iter()
            .cloned()
            .chain(panel_b.holes.iter().map(|h| h.iter().map(|&p| xform(p)).collect()))
            .collect(),
        internal_lines,
        zones,
        local_refinements: panel_a.local_refinements.clone(),
        arrange: panel_a.arrange.clone(),
        notches,
        seam_allowance_default_mm: panel_a.seam_allowance_default_mm,
        ..Default::default()
    };
    if out.seam_allowance_default_mm > 0.0 || !panel_a.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    Ok((out, report))
}

/// Marvelous Designer "Merge": rigidly align `panel_b`'s `edge_b` onto `panel_a`'s `edge_a`
/// and splice both loops into a single unified CCW panel preserving surviving edge names.
pub fn merge_panels_along_edge(
    panel_a: &PanelSpecV2,
    edge_a: &str,
    panel_b: &PanelSpecV2,
    edge_b: &str,
    merged_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    let (panel, _) =
        merge_panels_along_edge_with_remap(panel_a, edge_a, panel_b, edge_b, merged_id)?;
    Ok(panel)
}

/// Reflect a 2D point across infinite line `(p0, p1)`.
#[inline]
fn reflect_across_line(p: [f32; 2], p0: [f32; 2], p1: [f32; 2]) -> [f32; 2] {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len2 = (dx * dx + dy * dy).max(1e-12);
    let vx = p[0] - p0[0];
    let vy = p[1] - p0[1];
    let proj = (vx * dx + vy * dy) / len2;
    let qx = p0[0] + proj * dx;
    let qy = p0[1] + proj * dy;
    [2.0 * qx - p[0], 2.0 * qy - p[1]]
}

/// Topology-preserving Marvelous Designer "Unfold": mirror a half-pattern across a named fold edge
/// into a seamless full-width panel, preserving original edge names + `<name>_mirror` counterparts,
/// mirroring `notches`, `holes`, `internal_lines`, and `zones`, and emitting `TopologyRemapReport`.
pub fn unfold_panel_along_edge_with_remap(
    panel: &PanelSpecV2,
    fold_edge_name: &str,
    new_id: &str,
) -> Result<(PanelSpecV2, TopologyRemapReport), PatternError> {
    let (idx_f, pts_f) = extract_named_edge_points(panel, fold_edge_name)?;
    let p0 = pts_f[0];
    let p1 = *pts_f.last().unwrap();
    if dist2d(p0, p1) < 1e-6 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "fold edge has zero length".into(),
        });
    }

    let n = panel.outer_loop.len();
    let f_start = idx_f[0];
    let f_end = *idx_f.last().unwrap();

    // Collect open boundary vertex indices from f_end -> ... -> f_start (excluding fold interior)
    let mut half_orig_indices: Vec<usize> = Vec::with_capacity(n);
    let mut cur = f_end;
    for _ in 0..n {
        half_orig_indices.push(cur);
        if cur == f_start {
            break;
        }
        cur = (cur + 1) % n;
    }

    let mut full_loop: Vec<[f32; 2]> = Vec::with_capacity(half_orig_indices.len() * 2);
    let mut orig_map: HashMap<usize, usize> = HashMap::with_capacity(half_orig_indices.len());
    let mut mirror_map: HashMap<usize, usize> = HashMap::with_capacity(half_orig_indices.len());

    let push_pt = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
        if let Some(&last) = pts.last()
            && dist2d(last, p) <= 1e-5
        {
            return pts.len() - 1;
        }
        if pts.len() >= 2 && dist2d(pts[0], p) <= 1e-5 {
            return 0;
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    for &old_i in &half_orig_indices {
        let ni = push_pt(&mut full_loop, panel.outer_loop[old_i]);
        orig_map.insert(old_i, ni);
    }
    mirror_map.insert(f_start, orig_map[&f_start]);
    mirror_map.insert(f_end, orig_map[&f_end]);

    // Mirror interior vertices in reverse order so the unfolded perimeter stays CCW
    if half_orig_indices.len() > 2 {
        for &old_i in half_orig_indices[1..half_orig_indices.len() - 1].iter().rev() {
            let mp = reflect_across_line(panel.outer_loop[old_i], p0, p1);
            let ni = push_pt(&mut full_loop, mp);
            mirror_map.insert(old_i, ni);
        }
    }

    if full_loop.len() < 3 || signed_area_2d(&full_loop) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: new_id.into(),
            reason: "unfolded loop collapsed".into(),
        });
    }

    let mut report = TopologyRemapReport {
        op: "unfold_panel_along_edge".into(),
        removed_edges: vec![(panel.id.clone(), fold_edge_name.into())],
        ..Default::default()
    };

    let mut named_edges: Vec<NamedEdge> = Vec::with_capacity(panel.named_edges.len() * 2);
    for ne in &panel.named_edges {
        if ne.name == fold_edge_name {
            continue;
        }
        // Original half edge
        let mut orig_chain: Vec<usize> = ne
            .vertex_indices
            .iter()
            .filter_map(|v| orig_map.get(v).copied())
            .collect();
        orig_chain.dedup();
        if orig_chain.len() >= 2 {
            named_edges.push(NamedEdge {
                name: ne.name.clone(),
                vertex_indices: orig_chain,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: ne.name.clone(),
                old_t0: 0.0,
                old_t1: 1.0,
                new_panel: new_id.into(),
                new_edge: ne.name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
        }
        // Mirrored half edge (reversed to remain CCW)
        let mut mir_chain: Vec<usize> = ne
            .vertex_indices
            .iter()
            .rev()
            .filter_map(|v| mirror_map.get(v).copied())
            .collect();
        mir_chain.dedup();
        if mir_chain.len() >= 2 {
            let mir_name = format!("{}_mirror", ne.name);
            named_edges.push(NamedEdge {
                name: mir_name.clone(),
                vertex_indices: mir_chain,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: ne.name.clone(),
                old_t0: 0.0,
                old_t1: 1.0,
                new_panel: new_id.into(),
                new_edge: mir_name,
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: true,
            });
        }
    }

    // Preserve & mirror notches
    let mut notches: Vec<NotchSpec> = Vec::with_capacity(panel.notches.len() * 2);
    for nc in &panel.notches {
        if nc.edge == fold_edge_name {
            continue;
        }
        notches.push(nc.clone());
        notches.push(NotchSpec {
            id: format!("{}_mirror", nc.id),
            edge: format!("{}_mirror", nc.edge),
            u: (1.0 - nc.u).clamp(0.0, 1.0),
            depth_mm: nc.depth_mm,
            width_mm: nc.width_mm,
            count: nc.count,
            shape: nc.shape,
        });
    }

    // Mirror holes & internal lines
    let mut holes = panel.holes.clone();
    for h in &panel.holes {
        let mut mh: Vec<[f32; 2]> = h.iter().map(|&pt| reflect_across_line(pt, p0, p1)).collect();
        mh.reverse();
        holes.push(mh);
    }
    let mut internal_lines = panel.internal_lines.clone();
    internal_lines.push(InternalLine {
        id: format!("{fold_edge_name}_fold_line"),
        points_2d: vec![p0, p1],
        fold_angle_deg: None,
        fold_strength: 0.0,
    });
    for il in &panel.internal_lines {
        internal_lines.push(InternalLine {
            id: format!("{}_mirror", il.id),
            points_2d: il.points_2d.iter().map(|&pt| reflect_across_line(pt, p0, p1)).collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        });
    }

    let mut zones = panel.zones.clone();
    for z in &panel.zones {
        let mut poly: Vec<[f32; 2]> = z
            .polygon_2d
            .iter()
            .map(|&pt| reflect_across_line(pt, p0, p1))
            .collect();
        poly.reverse();
        zones.push(LocalZone {
            id: format!("{}_mirror", z.id),
            polygon_2d: poly,
            ..z.clone()
        });
    }

    let mut out = PanelSpecV2 {
        id: new_id.into(),
        fabric: panel.fabric.clone(),
        layer: panel.layer,
        grain_deg: panel.grain_deg,
        particle_distance_mm: panel.particle_distance_mm,
        mesh_mode: panel.mesh_mode,
        outer_loop: full_loop,
        named_edges,
        holes,
        internal_lines,
        zones,
        local_refinements: panel.local_refinements.clone(),
        arrange: panel.arrange.clone(),
        notches,
        seam_allowance_default_mm: panel.seam_allowance_default_mm,
        ..Default::default()
    };
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    Ok((out, report))
}

/// Marvelous Designer "Unfold": mirror a half-pattern across a named fold edge (e.g. `center_front`)
/// into a single seamless symmetric full-width panel, preserving named edges, notches, holes, and internal lines.
pub fn unfold_panel_along_edge(
    panel: &PanelSpecV2,
    fold_edge_name: &str,
    new_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    let (panel, _) = unfold_panel_along_edge_with_remap(panel, fold_edge_name, new_id)?;
    Ok(panel)
}

/// Marvelous Designer "Symmetric Pattern": clone a left/right mirrored pattern with preserved
/// named edges (re-indexed for CCW winding), mirrored notches, and mirrored 3D Bounding Volume arrangement.
pub fn clone_symmetric_pattern(
    panel: &PanelSpecV2,
    new_id: &str,
    axis_x: Option<f32>,
) -> Result<PanelSpecV2, PatternError> {
    let ax = axis_x.unwrap_or_else(|| {
        let min_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let max_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        0.5 * (min_x + max_x)
    });
    let mirror = |p: [f32; 2]| -> [f32; 2] { [2.0 * ax - p[0], p[1]] };
    let n = panel.outer_loop.len();
    let mut new_loop: Vec<[f32; 2]> = panel.outer_loop.iter().rev().map(|&p| mirror(p)).collect();
    if signed_area_2d(&new_loop) < 0.0 {
        new_loop.reverse();
    }
    let named_edges = panel
        .named_edges
        .iter()
        .map(|ne| NamedEdge {
            name: ne.name.clone(),
            vertex_indices: ne.vertex_indices.iter().rev().map(|&i| n - 1 - i).collect(),
        })
        .collect();
    let holes = panel
        .holes
        .iter()
        .map(|h| h.iter().rev().map(|&p| mirror(p)).collect())
        .collect();
    let internal_lines = panel
        .internal_lines
        .iter()
        .map(|il| InternalLine {
            id: il.id.clone(),
            points_2d: il.points_2d.iter().map(|&p| mirror(p)).collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        })
        .collect();
    let notches = panel
        .notches
        .iter()
        .map(|nc| NotchSpec {
            id: nc.id.clone(),
            edge: nc.edge.clone(),
            u: (1.0 - nc.u).clamp(0.0, 1.0),
            depth_mm: nc.depth_mm,
            width_mm: nc.width_mm,
            count: nc.count,
            shape: nc.shape,
        })
        .collect();
    let arrange = panel.arrange.as_ref().map(|arr| match arr {
        ArrangeSpecV2::BvWrap {
            group,
            h_norm,
            theta_deg,
            offset_mm,
            curvature_ratio,
        } => {
            let mg = match group {
                BvGroup::ArmL => BvGroup::ArmR,
                BvGroup::ArmR => BvGroup::ArmL,
                BvGroup::LegL => BvGroup::LegR,
                BvGroup::LegR => BvGroup::LegL,
                other => *other,
            };
            ArrangeSpecV2::BvWrap {
                group: mg,
                h_norm: *h_norm,
                theta_deg: -theta_deg,
                offset_mm: *offset_mm,
                curvature_ratio: *curvature_ratio,
            }
        }
        other => other.clone(),
    });

    let mut out = PanelSpecV2 {
        id: new_id.into(),
        fabric: panel.fabric.clone(),
        layer: panel.layer,
        grain_deg: -panel.grain_deg,
        particle_distance_mm: panel.particle_distance_mm,
        mesh_mode: panel.mesh_mode,
        outer_loop: new_loop,
        named_edges,
        holes,
        internal_lines,
        zones: panel.zones.clone(),
        local_refinements: panel.local_refinements.clone(),
        arrange,
        notches,
        seam_allowance_default_mm: panel.seam_allowance_default_mm,
        ..Default::default()
    };
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }
    Ok(out)
}

/// Index-safe Edge V-Dart insertion with `TopologyRemapReport`: inserts dart vertices into
/// `edge_name`, shifts/updates ALL downstream `named_edges` indices, splits the host edge into
/// `<edge>_a` and `<edge>_b`, updates `notches` `u` parameters, and returns the dart-closing seam.
pub fn add_edge_dart_with_remap(
    panel: &PanelSpecV2,
    edge_name: &str,
    u_center: f32,
    dart_width_m: f32,
    dart_depth_m: f32,
    dart_seam_id: &str,
) -> Result<(PanelSpecV2, SeamSpecV2, TopologyRemapReport), PatternError> {
    if !dart_width_m.is_finite()
        || dart_width_m <= 1e-4
        || !dart_depth_m.is_finite()
        || dart_depth_m <= 1e-4
    {
        return Err(PatternError::InvalidParam {
            param: "dart_width/depth".into(),
            reason: "must be > 0.1 mm".into(),
        });
    }
    let (idx_e, pts_e) = extract_named_edge_points(panel, edge_name)?;
    let total = polyline_arc_length(&pts_e);
    if dart_width_m >= 0.85 * total {
        return Err(PatternError::InvalidParam {
            param: "dart_width_m".into(),
            reason: "dart width exceeds 85% of host edge length".into(),
        });
    }
    let half_u = (0.5 * dart_width_m / total).clamp(0.01, 0.4);
    let uc = u_center.clamp(half_u + 0.02, 1.0 - half_u - 0.02);
    let u_left = uc - half_u;
    let u_right = uc + half_u;

    let (p_left, tan) = sample_polyline_at_u(&pts_e, u_left)?;
    let (p_mid, _) = sample_polyline_at_u(&pts_e, uc)?;
    let (p_right, _) = sample_polyline_at_u(&pts_e, u_right)?;

    // Inward normal for CCW boundary is left-hand perpendicular (-ty, tx)
    let in_n = [-tan[1], tan[0]];
    let apex = [
        p_mid[0] + in_n[0] * dart_depth_m,
        p_mid[1] + in_n[1] * dart_depth_m,
    ];

    // Preserve curved host edge interior vertices outside [u_left, u_right]
    let mut cum_u = Vec::with_capacity(pts_e.len());
    let mut acc = 0.0_f32;
    cum_u.push(0.0_f32);
    for w in pts_e.windows(2) {
        acc += dist2d(w[0], w[1]);
        cum_u.push((acc / total.max(1e-8)).clamp(0.0, 1.0));
    }
    let mut pre_interior: Vec<(usize, [f32; 2])> = Vec::new();
    let mut post_interior: Vec<(usize, [f32; 2])> = Vec::new();
    let mut host_interior_set: HashSet<usize> = HashSet::new();
    for k in 1..(idx_e.len() - 1) {
        let orig_v = idx_e[k];
        host_interior_set.insert(orig_v);
        if cum_u[k] < u_left - 1e-4 {
            pre_interior.push((orig_v, pts_e[k]));
        } else if cum_u[k] > u_right + 1e-4 {
            post_interior.push((orig_v, pts_e[k]));
        }
    }

    let n = panel.outer_loop.len();
    let e_start = idx_e[0];
    let e_end = *idx_e.last().unwrap();

    let mut new_loop: Vec<[f32; 2]> = Vec::with_capacity(n + 3);
    let mut old_to_new: Vec<Option<usize>> = vec![None; n];
    let mut pre_chain: Vec<usize> = Vec::new();
    let mut post_chain: Vec<usize> = Vec::new();
    let mut dart_left_idx = 0usize;
    let mut dart_apex_idx = 0usize;
    let mut dart_right_idx = 0usize;

    for i in 0..n {
        if host_interior_set.contains(&i) {
            continue;
        }
        let cur_idx = new_loop.len();
        new_loop.push(panel.outer_loop[i]);
        old_to_new[i] = Some(cur_idx);

        if i == e_start {
            pre_chain.push(cur_idx);
            for &(orig_v, pt) in &pre_interior {
                let idx = new_loop.len();
                new_loop.push(pt);
                old_to_new[orig_v] = Some(idx);
                pre_chain.push(idx);
            }
            dart_left_idx = new_loop.len();
            new_loop.push(p_left);
            pre_chain.push(dart_left_idx);

            dart_apex_idx = new_loop.len();
            new_loop.push(apex);

            dart_right_idx = new_loop.len();
            new_loop.push(p_right);
            post_chain.push(dart_right_idx);

            for &(orig_v, pt) in &post_interior {
                let idx = new_loop.len();
                new_loop.push(pt);
                old_to_new[orig_v] = Some(idx);
                post_chain.push(idx);
            }
        }
    }
    let e_end_new = old_to_new[e_end].ok_or_else(|| PatternError::InvalidGeometry {
        panel: panel.id.clone(),
        reason: "host edge end vertex missing after dart insertion".into(),
    })?;
    post_chain.push(e_end_new);

    let left_name = format!("{dart_seam_id}_leg_a");
    let right_name = format!("{dart_seam_id}_leg_b");
    let host_a_name = format!("{edge_name}_a");
    let host_b_name = format!("{edge_name}_b");

    let mut report = TopologyRemapReport {
        op: "add_edge_dart".into(),
        ..Default::default()
    };

    // Rebuild ALL named_edges with shifted vertex indices
    let mut new_edges: Vec<NamedEdge> = Vec::with_capacity(panel.named_edges.len() + 3);
    for ne in &panel.named_edges {
        if ne.name == edge_name {
            new_edges.push(NamedEdge {
                name: host_a_name.clone(),
                vertex_indices: pre_chain.clone(),
            });
            new_edges.push(NamedEdge {
                name: left_name.clone(),
                vertex_indices: vec![dart_left_idx, dart_apex_idx],
            });
            new_edges.push(NamedEdge {
                name: right_name.clone(),
                vertex_indices: vec![dart_apex_idx, dart_right_idx],
            });
            new_edges.push(NamedEdge {
                name: host_b_name.clone(),
                vertex_indices: post_chain.clone(),
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: edge_name.into(),
                old_t0: 0.0,
                old_t1: u_left,
                new_panel: panel.id.clone(),
                new_edge: host_a_name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: edge_name.into(),
                old_t0: u_right,
                old_t1: 1.0,
                new_panel: panel.id.clone(),
                new_edge: host_b_name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
        } else {
            let mut remapped: Vec<usize> = ne
                .vertex_indices
                .iter()
                .filter_map(|&v| old_to_new.get(v).and_then(|&x| x))
                .collect();
            remapped.dedup();
            if remapped.len() >= 2 {
                new_edges.push(NamedEdge {
                    name: ne.name.clone(),
                    vertex_indices: remapped,
                });
                report.remapped_edges.push(EdgeRemapEntry {
                    old_panel: panel.id.clone(),
                    old_edge: ne.name.clone(),
                    old_t0: 0.0,
                    old_t1: 1.0,
                    new_panel: panel.id.clone(),
                    new_edge: ne.name.clone(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                });
            }
        }
    }

    // Update notches: host edge notches remap onto host_a or host_b
    let mut new_notches: Vec<NotchSpec> = Vec::with_capacity(panel.notches.len());
    for nc in &panel.notches {
        if nc.edge == edge_name {
            if nc.u <= u_left + 1e-4 {
                new_notches.push(NotchSpec {
                    edge: host_a_name.clone(),
                    u: (nc.u / u_left.max(1e-6)).clamp(0.0, 1.0),
                    ..nc.clone()
                });
            } else if nc.u >= u_right - 1e-4 {
                new_notches.push(NotchSpec {
                    edge: host_b_name.clone(),
                    u: ((nc.u - u_right) / (1.0 - u_right).max(1e-6)).clamp(0.0, 1.0),
                    ..nc.clone()
                });
            } else {
                report.warnings.push(format!(
                    "notch '{}' at u={:.3} fell inside dart opening on '{}' and was removed",
                    nc.id, nc.u, edge_name
                ));
            }
        } else {
            new_notches.push(nc.clone());
        }
    }

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    out.named_edges = new_edges;
    out.notches = new_notches;
    out.anchors.clear();
    out.curve_edges.clear();
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    let seam = SeamSpecV2 {
        id: dart_seam_id.into(),
        side_m: vec![EdgeRef::boundary(&panel.id, left_name, 0.0, 1.0)],
        side_n: vec![EdgeRef::boundary(&panel.id, right_name, 0.0, 1.0)],
        reverse: ReverseMode::Reversed,
        anchors: vec![],
        seam_type: SeamType::Turned,
        fold_angle_deg: 0.0,
        fold_strength: 65.0,
        tension: None,
        sublayer: SublayerOrder::Auto,
        tape: None,
        weld: true,
        add_bend_across_weld: true,
        compliance: 1e-5,
        ..Default::default()
    };

    Ok((out, seam, report))
}

/// Cut an edge V-dart into a named boundary edge and generate its dart-closing `SeamSpecV2`,
/// shifting all downstream `named_edges` indices and updating `notches` safely.
pub fn add_edge_dart(
    panel: &PanelSpecV2,
    edge_name: &str,
    u_center: f32,
    dart_width_m: f32,
    dart_depth_m: f32,
    dart_seam_id: &str,
) -> Result<(PanelSpecV2, SeamSpecV2), PatternError> {
    let (out, seam, _) = add_edge_dart_with_remap(
        panel,
        edge_name,
        u_center,
        dart_width_m,
        dart_depth_m,
        dart_seam_id,
    )?;
    Ok((out, seam))
}

/// Locate which segment index `k` of `pts` contains normalized arc parameter `u in [0, 1]`.
fn locate_segment_at_u(pts: &[[f32; 2]], u: f32) -> (usize, f32, [f32; 2]) {
    let total = polyline_arc_length(pts).max(1e-8);
    let target = u.clamp(0.0, 1.0) * total;
    let mut acc = 0.0_f32;
    for (k, w) in pts.windows(2).enumerate() {
        let seg = dist2d(w[0], w[1]);
        if acc + seg >= target - 1e-7 || k + 2 == pts.len() {
            let local_t = if seg > 1e-10 {
                ((target - acc) / seg).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let pt = [
                w[0][0] + local_t * (w[1][0] - w[0][0]),
                w[0][1] + local_t * (w[1][1] - w[0][1]),
            ];
            return (k, local_t, pt);
        }
        acc += seg;
    }
    let last = pts.len().saturating_sub(2);
    (last, 1.0, *pts.last().unwrap())
}

/// Topology-preserving Marvelous Designer "Rotate Dart" (Classic Tailoring Dart Transfer):
/// Closes an existing edge dart `(dart_leg_a, dart_leg_b)` around `pivot_xy` and opens the
/// exact angular wedge at `target_edge_name` (`target_u`), preserving all surviving `named_edges`
/// names, remapping `notches`, and emitting a `TopologyRemapReport`.
pub fn rotate_dart_with_remap(
    panel: &PanelSpecV2,
    dart_leg_a: &str,
    dart_leg_b: &str,
    pivot_xy: [f32; 2],
    target_edge_name: &str,
    target_u: f32,
) -> Result<(PanelSpecV2, f32, TopologyRemapReport), PatternError> {
    if !target_u.is_finite() || !(0.01..=0.99).contains(&target_u) {
        return Err(PatternError::InvalidParam {
            param: "target_u".into(),
            reason: "must lie in [0.01, 0.99]".into(),
        });
    }
    let (idx_a_raw, pts_a_raw) = extract_named_edge_points(panel, dart_leg_a)?;
    let (idx_b_raw, pts_b_raw) = extract_named_edge_points(panel, dart_leg_b)?;
    let (idx_t, pts_t) = extract_named_edge_points(panel, target_edge_name)?;

    // Ensure (idx_a, idx_b) are ordered CCW around the dart apex (idx_a ends at apex, idx_b starts at apex)
    let (idx_a, pts_a, idx_b, pts_b) = if *idx_a_raw.last().unwrap() == idx_b_raw[0] {
        (idx_a_raw, pts_a_raw, idx_b_raw, pts_b_raw)
    } else if *idx_b_raw.last().unwrap() == idx_a_raw[0] {
        (idx_b_raw, pts_b_raw, idx_a_raw, pts_a_raw)
    } else {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "dart_leg_a and dart_leg_b must share the dart apex vertex".into(),
        });
    };

    let a_outer_idx = idx_a[0];
    let b_outer_idx = *idx_b.last().unwrap();
    let leg_a_outer = pts_a[0];
    let leg_b_outer = *pts_b.last().unwrap();

    let ang_a = (leg_a_outer[1] - pivot_xy[1]).atan2(leg_a_outer[0] - pivot_xy[0]);
    let ang_b = (leg_b_outer[1] - pivot_xy[1]).atan2(leg_b_outer[0] - pivot_xy[0]);
    let mut dart_angle = ang_b - ang_a;
    while dart_angle > std::f32::consts::PI {
        dart_angle -= std::f32::consts::TAU;
    }
    while dart_angle < -std::f32::consts::PI {
        dart_angle += std::f32::consts::TAU;
    }
    if dart_angle.abs() < 1e-4 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "source dart opening angle is zero".into(),
        });
    }

    let rot_angle = -dart_angle;
    let (sin_r, cos_r) = rot_angle.sin_cos();
    let rotate_pt = |p: [f32; 2]| -> [f32; 2] {
        let rx = p[0] - pivot_xy[0];
        let ry = p[1] - pivot_xy[1];
        [
            pivot_xy[0] + rx * cos_r - ry * sin_r,
            pivot_xy[1] + rx * sin_r + ry * cos_r,
        ]
    };

    let (slash_seg_k, _, slash_pt) = locate_segment_at_u(&pts_t, target_u);
    let slash_v0 = idx_t[slash_seg_k];
    let slash_v1 = idx_t[slash_seg_k + 1];

    // Collect removed dart interior vertices (everything strictly between a_outer and b_outer)
    let mut removed_verts: HashSet<usize> = HashSet::new();
    for &v in &idx_a[1..] {
        removed_verts.insert(v);
    }
    for &v in &idx_b[..idx_b.len() - 1] {
        removed_verts.insert(v);
    }

    // Walk CCW from b_outer -> ... -> slash_v0 (mobile sector, rotated by rot_angle),
    // open new dart wedge [rot(slash_pt), pivot_xy, slash_pt],
    // then walk stationary sector slash_v1 -> ... -> a_outer (which meets rot(b_outer) == a_outer!).
    let n = panel.outer_loop.len();
    let mut mobile_verts: Vec<usize> = Vec::new();
    let mut cur = b_outer_idx;
    let mut reached_slash = false;
    for _ in 0..n {
        if !removed_verts.contains(&cur) {
            mobile_verts.push(cur);
        }
        if cur == slash_v0 {
            reached_slash = true;
            break;
        }
        cur = (cur + 1) % n;
    }
    if !reached_slash {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "could not traverse CCW from dart to target edge".into(),
        });
    }

    let mut stationary_verts: Vec<usize> = Vec::new();
    cur = slash_v1;
    for _ in 0..n {
        if !removed_verts.contains(&cur) {
            stationary_verts.push(cur);
        }
        if cur == a_outer_idx {
            break;
        }
        cur = (cur + 1) % n;
    }

    // Assemble new CCW loop:
    // stationary_verts (ending at a_outer_idx), then mobile_verts[1..] (rotated; mobile_verts[0]=b_outer maps to a_outer!),
    // then rot(slash_pt) -> pivot_xy -> slash_pt (which closes back to stationary_verts[0] = slash_v1)
    let mut new_loop: Vec<[f32; 2]> = Vec::with_capacity(n + 2);
    let mut old_to_new: HashMap<usize, usize> = HashMap::with_capacity(n);

    for &v in &stationary_verts {
        let ni = new_loop.len();
        new_loop.push(panel.outer_loop[v]);
        old_to_new.insert(v, ni);
    }
    // b_outer rotates onto a_outer, closing the source dart
    let a_outer_new = old_to_new[&a_outer_idx];
    old_to_new.insert(b_outer_idx, a_outer_new);

    for &v in mobile_verts.iter().skip(1) {
        let ni = new_loop.len();
        new_loop.push(rotate_pt(panel.outer_loop[v]));
        old_to_new.insert(v, ni);
    }

    let rot_slash_idx = new_loop.len();
    new_loop.push(rotate_pt(slash_pt));
    let pivot_idx = new_loop.len();
    new_loop.push(pivot_xy);
    let stat_slash_idx = new_loop.len();
    new_loop.push(slash_pt);

    if signed_area_2d(&new_loop) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "dart rotation collapsed or inverted panel".into(),
        });
    }

    let target_a_name = format!("{target_edge_name}_a");
    let target_b_name = format!("{target_edge_name}_b");
    let new_leg_a_name = format!("{target_edge_name}_dart_leg_a");
    let new_leg_b_name = format!("{target_edge_name}_dart_leg_b");

    let mut report = TopologyRemapReport {
        op: "rotate_dart".into(),
        removed_edges: vec![
            (panel.id.clone(), dart_leg_a.into()),
            (panel.id.clone(), dart_leg_b.into()),
        ],
        ..Default::default()
    };

    let mut new_edges: Vec<NamedEdge> = Vec::with_capacity(panel.named_edges.len() + 2);
    for ne in &panel.named_edges {
        if ne.name == dart_leg_a || ne.name == dart_leg_b {
            continue;
        }
        if ne.name == target_edge_name {
            let mut chain_a: Vec<usize> = idx_t[..=slash_seg_k]
                .iter()
                .filter_map(|v| old_to_new.get(v).copied())
                .collect();
            chain_a.push(rot_slash_idx);
            chain_a.dedup();

            let mut chain_b: Vec<usize> = vec![stat_slash_idx];
            chain_b.extend(
                idx_t[(slash_seg_k + 1)..]
                    .iter()
                    .filter_map(|v| old_to_new.get(v).copied()),
            );
            chain_b.dedup();

            new_edges.push(NamedEdge {
                name: target_a_name.clone(),
                vertex_indices: chain_a,
            });
            new_edges.push(NamedEdge {
                name: new_leg_a_name.clone(),
                vertex_indices: vec![rot_slash_idx, pivot_idx],
            });
            new_edges.push(NamedEdge {
                name: new_leg_b_name.clone(),
                vertex_indices: vec![pivot_idx, stat_slash_idx],
            });
            new_edges.push(NamedEdge {
                name: target_b_name.clone(),
                vertex_indices: chain_b,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: target_edge_name.into(),
                old_t0: 0.0,
                old_t1: target_u,
                new_panel: panel.id.clone(),
                new_edge: target_a_name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
            report.remapped_edges.push(EdgeRemapEntry {
                old_panel: panel.id.clone(),
                old_edge: target_edge_name.into(),
                old_t0: target_u,
                old_t1: 1.0,
                new_panel: panel.id.clone(),
                new_edge: target_b_name.clone(),
                new_t0: 0.0,
                new_t1: 1.0,
                reversed: false,
            });
        } else {
            let mut remapped: Vec<usize> = ne
                .vertex_indices
                .iter()
                .filter_map(|v| old_to_new.get(v).copied())
                .collect();
            remapped.dedup();
            if remapped.len() >= 2 {
                new_edges.push(NamedEdge {
                    name: ne.name.clone(),
                    vertex_indices: remapped,
                });
                report.remapped_edges.push(EdgeRemapEntry {
                    old_panel: panel.id.clone(),
                    old_edge: ne.name.clone(),
                    old_t0: 0.0,
                    old_t1: 1.0,
                    new_panel: panel.id.clone(),
                    new_edge: ne.name.clone(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                });
            }
        }
    }

    // Remap notches
    let mut new_notches: Vec<NotchSpec> = Vec::with_capacity(panel.notches.len());
    for nc in &panel.notches {
        if nc.edge == dart_leg_a || nc.edge == dart_leg_b {
            continue;
        }
        if nc.edge == target_edge_name {
            if nc.u <= target_u {
                new_notches.push(NotchSpec {
                    edge: target_a_name.clone(),
                    u: (nc.u / target_u.max(1e-6)).clamp(0.0, 1.0),
                    ..nc.clone()
                });
            } else {
                new_notches.push(NotchSpec {
                    edge: target_b_name.clone(),
                    u: ((nc.u - target_u) / (1.0 - target_u).max(1e-6)).clamp(0.0, 1.0),
                    ..nc.clone()
                });
            }
        } else {
            new_notches.push(nc.clone());
        }
    }

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    out.named_edges = new_edges;
    out.notches = new_notches;
    out.anchors.clear();
    out.curve_edges.clear();
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    Ok((out, dart_angle.abs().to_degrees(), report))
}

/// Marvelous Designer "Rotate Dart" (Classic Tailoring Dart Transfer):
/// Closes an existing edge dart `(dart_leg_a, dart_leg_b)` around `pivot_xy` and opens the
/// exact angular wedge at `target_edge_name` (`target_u`), preserving panel surface area and edge names.
pub fn rotate_dart(
    panel: &PanelSpecV2,
    dart_leg_a: &str,
    dart_leg_b: &str,
    pivot_xy: [f32; 2],
    target_edge_name: &str,
    target_u: f32,
) -> Result<(PanelSpecV2, f32), PatternError> {
    let (out, deg, _) = rotate_dart_with_remap(
        panel,
        dart_leg_a,
        dart_leg_b,
        pivot_xy,
        target_edge_name,
        target_u,
    )?;
    Ok((out, deg))
}

/// Slash & Spread mode (MD Fullness tool).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpreadMode {
    /// Rotate mobile side around `hinge_xy` by `amount` degrees (flared skirt / bishop sleeve).
    PivotAngleDeg,
    /// Translate mobile side perpendicular to slash line by `amount` meters (parallel gather fullness).
    ParallelMeters,
}

/// True boundary-splitting Marvelous Designer "Fullness (Slash & Spread)" with `TopologyRemapReport`:
/// Explicitly splits `outer_loop` at `slash_pt` (and the opposite slash-line crossing when needed)
/// before rotating/translating the spreading half, keeping all `named_edges` valid with updated
/// vertex indices.
pub fn slash_and_spread_with_remap(
    panel: &PanelSpecV2,
    slash_edge_name: &str,
    slash_u: f32,
    hinge_xy: [f32; 2],
    amount: f32,
    mode: SpreadMode,
) -> Result<(PanelSpecV2, TopologyRemapReport), PatternError> {
    if !amount.is_finite() || amount.abs() < 1e-5 {
        return Err(PatternError::InvalidParam {
            param: "amount".into(),
            reason: "spread amount must be finite and non-zero".into(),
        });
    }
    if !slash_u.is_finite() || !(0.01..=0.99).contains(&slash_u) {
        return Err(PatternError::InvalidParam {
            param: "slash_u".into(),
            reason: "must lie in [0.01, 0.99]".into(),
        });
    }
    let (idx_e, pts_e) = extract_named_edge_points(panel, slash_edge_name)?;
    let (slash_seg_k, slash_local_t, slash_pt) = locate_segment_at_u(&pts_e, slash_u);
    let slash_v0 = idx_e[slash_seg_k];
    let slash_v1 = idx_e[slash_seg_k + 1];

    let slash_dir = [slash_pt[0] - hinge_xy[0], slash_pt[1] - hinge_xy[1]];
    let s_len = slash_dir[0].hypot(slash_dir[1]);
    if s_len < 1e-5 {
        return Err(PatternError::InvalidParam {
            param: "hinge_xy".into(),
            reason: "hinge point coincides with slash point".into(),
        });
    }
    // Normal pointing to mobile side (right side of vector hinge -> slash_pt)
    let mobile_n = [slash_dir[1] / s_len, -slash_dir[0] / s_len];

    let xform_mobile = |p: [f32; 2]| -> [f32; 2] {
        match mode {
            SpreadMode::PivotAngleDeg => {
                let rad = -amount.to_radians();
                let (sr, cr) = rad.sin_cos();
                let rx = p[0] - hinge_xy[0];
                let ry = p[1] - hinge_xy[1];
                [
                    hinge_xy[0] + rx * cr - ry * sr,
                    hinge_xy[1] + rx * sr + ry * cr,
                ]
            }
            SpreadMode::ParallelMeters => [
                p[0] + mobile_n[0] * amount,
                p[1] + mobile_n[1] * amount,
            ],
        }
    };

    let side_of = |p: [f32; 2]| -> f32 {
        (p[0] - hinge_xy[0]) * mobile_n[0] + (p[1] - hinge_xy[1]) * mobile_n[1]
    };

    // Walk every original boundary segment (i -> (i+1)%n), explicitly splitting at slash_pt
    // AND at any opposite crossing of the slash line (side sign change) so no edge stretches blindly!
    let n = panel.outer_loop.len();
    let mut new_loop: Vec<[f32; 2]> = Vec::with_capacity(n + 4);
    let mut old_to_new: Vec<usize> = vec![0; n];
    // Extra inserted vertices along directed original segment (u, v) in order
    let mut seg_inserts: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    for i in 0..n {
        let j = (i + 1) % n;
        let pi = panel.outer_loop[i];
        let pj = panel.outer_loop[j];
        let si = side_of(pi);
        let sj = side_of(pj);

        let pi_out = if si > 1e-6 { xform_mobile(pi) } else { pi };
        let vi_new = new_loop.len();
        new_loop.push(pi_out);
        old_to_new[i] = vi_new;

        let is_slash_seg = (i == slash_v0 && j == slash_v1) || (i == slash_v1 && j == slash_v0);
        if is_slash_seg && slash_local_t > 1e-5 && slash_local_t < 1.0 - 1e-5 {
            // Explicit boundary split at slash_pt: open the wedge between stationary and mobile copies
            let sp_stat = slash_pt;
            let sp_mob = xform_mobile(slash_pt);
            let mut ins = Vec::with_capacity(2);
            if si > 0.0 {
                // Walking from mobile -> stationary: emit mobile copy first, then stationary copy
                let i_mob = new_loop.len();
                new_loop.push(sp_mob);
                ins.push(i_mob);
                if dist2d(sp_mob, sp_stat) > 1e-6 {
                    let i_stat = new_loop.len();
                    new_loop.push(sp_stat);
                    ins.push(i_stat);
                }
            } else {
                // Walking from stationary -> mobile: emit stationary copy first, then mobile copy
                let i_stat = new_loop.len();
                new_loop.push(sp_stat);
                ins.push(i_stat);
                if dist2d(sp_stat, sp_mob) > 1e-6 {
                    let i_mob = new_loop.len();
                    new_loop.push(sp_mob);
                    ins.push(i_mob);
                }
            }
            seg_inserts.insert((i, j), ins);
        } else if (si > 1e-6 && sj < -1e-6) || (si < -1e-6 && sj > 1e-6) {
            // Opposite boundary edge crosses the slash line at hinge / parallel split
            let t = (si / (si - sj)).clamp(0.0, 1.0);
            let cross_pt = [pi[0] + t * (pj[0] - pi[0]), pi[1] + t * (pj[1] - pi[1])];
            let cross_mob = xform_mobile(cross_pt);
            let mut ins = Vec::with_capacity(2);
            if si > 0.0 {
                let i_mob = new_loop.len();
                new_loop.push(cross_mob);
                ins.push(i_mob);
                if dist2d(cross_mob, cross_pt) > 1e-5 {
                    let i_stat = new_loop.len();
                    new_loop.push(cross_pt);
                    ins.push(i_stat);
                }
            } else {
                let i_stat = new_loop.len();
                new_loop.push(cross_pt);
                ins.push(i_stat);
                if dist2d(cross_pt, cross_mob) > 1e-5 {
                    let i_mob = new_loop.len();
                    new_loop.push(cross_mob);
                    ins.push(i_mob);
                }
            }
            seg_inserts.insert((i, j), ins);
        }
    }

    if signed_area_2d(&new_loop) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "slash_and_spread collapsed or inverted panel".into(),
        });
    }

    // Rebuild all named_edges keeping every edge valid with exact shifted + inserted indices
    let mut report = TopologyRemapReport {
        op: "slash_and_spread".into(),
        ..Default::default()
    };
    let mut new_edges: Vec<NamedEdge> = Vec::with_capacity(panel.named_edges.len());
    for ne in &panel.named_edges {
        let mut chain: Vec<usize> = Vec::with_capacity(ne.vertex_indices.len() + 2);
        for (pos, &v) in ne.vertex_indices.iter().enumerate() {
            let mapped_v = old_to_new[v];
            if chain.last().copied() != Some(mapped_v) {
                chain.push(mapped_v);
            }
            if pos + 1 < ne.vertex_indices.len() {
                let v_next = ne.vertex_indices[pos + 1];
                if let Some(ins) = seg_inserts.get(&(v, v_next)) {
                    for &iv in ins {
                        if chain.last().copied() != Some(iv) {
                            chain.push(iv);
                        }
                    }
                }
            }
        }
        new_edges.push(NamedEdge {
            name: ne.name.clone(),
            vertex_indices: chain,
        });
        report.remapped_edges.push(EdgeRemapEntry {
            old_panel: panel.id.clone(),
            old_edge: ne.name.clone(),
            old_t0: 0.0,
            old_t1: 1.0,
            new_panel: panel.id.clone(),
            new_edge: ne.name.clone(),
            new_t0: 0.0,
            new_t1: 1.0,
            reversed: false,
        });
    }

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    out.named_edges = new_edges;
    out.anchors.clear();
    out.curve_edges.clear();
    out.internal_lines.push(InternalLine {
        id: format!("slash_{slash_edge_name}"),
        points_2d: vec![hinge_xy, slash_pt],
        fold_angle_deg: None,
        fold_strength: 0.0,
    });
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    Ok((out, report))
}

/// Marvelous Designer "Fullness (Slash & Spread)":
/// Explicitly splits `outer_loop` at `slash_pt` along `slash_edge_name`, spreads the mobile half
/// by `amount` (degrees in `PivotAngleDeg` or meters in `ParallelMeters`), and keeps all
/// `named_edges` valid with updated vertex indices.
pub fn slash_and_spread(
    panel: &PanelSpecV2,
    slash_edge_name: &str,
    slash_u: f32,
    hinge_xy: [f32; 2],
    amount: f32,
    mode: SpreadMode,
) -> Result<PanelSpecV2, PatternError> {
    let (out, _) =
        slash_and_spread_with_remap(panel, slash_edge_name, slash_u, hinge_xy, amount, mode)?;
    Ok(out)
}

/// Marvelous Designer / CLO 3D "Trace as Pattern": extract a closed shape defined by one or more
/// `internal_lines` (`line_ids`) on `panel` into a new standalone CCW `PanelSpecV2` ready for
/// superimposition (e.g., patch pockets, plackets, facings, yoke overlays).
pub fn trace_internal_shape(
    panel: &PanelSpecV2,
    line_ids: &[String],
    new_panel_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    if line_ids.is_empty() {
        return Err(PatternError::InvalidParam {
            param: "line_ids".into(),
            reason: "at least one internal line id is required".into(),
        });
    }
    let mut selected: Vec<(&str, Vec<[f32; 2]>)> = Vec::with_capacity(line_ids.len());
    for id in line_ids {
        let il = panel
            .internal_lines
            .iter()
            .find(|l| &l.id == id)
            .ok_or_else(|| PatternError::InvalidParam {
                param: "line_ids".into(),
                reason: format!("internal line '{id}' not found on panel '{}'", panel.id),
            })?;
        if il.points_2d.len() < 2 {
            return Err(PatternError::InvalidGeometry {
                panel: panel.id.clone(),
                reason: format!("internal line '{id}' has fewer than 2 points"),
            });
        }
        selected.push((il.id.as_str(), il.points_2d.clone()));
    }

    // Order selected polylines head-to-tail into a closed loop
    let mut ordered: Vec<(String, Vec<[f32; 2]>)> = Vec::with_capacity(selected.len());
    let mut remaining: Vec<(&str, Vec<[f32; 2]>)> = selected;
    let first = remaining.remove(0);
    ordered.push((first.0.to_string(), first.1));

    while !remaining.is_empty() {
        let tail = *ordered.last().unwrap().1.last().unwrap();
        let mut best_i = 0usize;
        let mut best_rev = false;
        let mut best_d = f32::INFINITY;
        for (i, (_, pts)) in remaining.iter().enumerate() {
            let d_front = dist2d(tail, pts[0]);
            if d_front < best_d {
                best_d = d_front;
                best_i = i;
                best_rev = false;
            }
            let d_back = dist2d(tail, *pts.last().unwrap());
            if d_back < best_d {
                best_d = d_back;
                best_i = i;
                best_rev = true;
            }
        }
        let (lid, mut pts) = remaining.remove(best_i);
        if best_rev {
            pts.reverse();
        }
        ordered.push((lid.to_string(), pts));
    }

    // Build loop vertices and track per-line edge spans
    let mut loop_pts: Vec<[f32; 2]> = Vec::new();
    let mut edge_chains: Vec<(String, Vec<usize>)> = Vec::with_capacity(ordered.len());

    let push_pt = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
        if let Some(&last) = pts.last()
            && dist2d(last, p) <= 1e-5
        {
            return pts.len() - 1;
        }
        if pts.len() >= 2 && dist2d(pts[0], p) <= 1e-5 {
            return 0;
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    for (lid, pts) in &ordered {
        let mut chain = Vec::with_capacity(pts.len());
        for &p in pts {
            let idx = push_pt(&mut loop_pts, p);
            if chain.last().copied() != Some(idx) {
                chain.push(idx);
            }
        }
        if chain.len() >= 2 {
            edge_chains.push((lid.clone(), chain));
        }
    }

    if loop_pts.len() < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: new_panel_id.into(),
            reason: "traced internal shape has fewer than 3 distinct vertices".into(),
        });
    }
    let area = signed_area_2d(&loop_pts);
    if area.abs() <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: new_panel_id.into(),
            reason: "traced internal shape has zero area".into(),
        });
    }

    let n = loop_pts.len();
    let mut named_edges: Vec<NamedEdge> = if ordered.len() == 1 {
        // Single closed internal line -> create clean perimeter edge_0..edge_{n-1}
        if area < 0.0 {
            loop_pts.reverse();
        }
        (0..n)
            .map(|i| NamedEdge {
                name: format!("edge_{i}"),
                vertex_indices: vec![i, (i + 1) % n],
            })
            .collect()
    } else {
        if area < 0.0 {
            loop_pts.reverse();
            for (_, chain) in &mut edge_chains {
                chain.reverse();
                for idx in chain.iter_mut() {
                    *idx = n - 1 - *idx;
                }
            }
            edge_chains.reverse();
        }
        edge_chains
            .into_iter()
            .map(|(name, vertex_indices)| NamedEdge {
                name,
                vertex_indices,
            })
            .collect()
    };

    // Ensure closing edge exists if last chain didn't close to vertex 0
    if ordered.len() > 1 && !named_edges.is_empty() {
        let first_v = named_edges[0].vertex_indices[0];
        if let Some(last) = named_edges.last_mut()
            && *last.vertex_indices.last().unwrap() != first_v
        {
            last.vertex_indices.push(first_v);
        }
    }

    Ok(PanelSpecV2 {
        id: new_panel_id.into(),
        fabric: panel.fabric.clone(),
        layer: panel.layer + 1,
        grain_deg: panel.grain_deg,
        particle_distance_mm: panel.particle_distance_mm,
        mesh_mode: panel.mesh_mode,
        outer_loop: loop_pts,
        named_edges,
        arrange: Some(ArrangeSpecV2::Superimpose {
            target_panel: panel.id.clone(),
            mode: SuperimposeMode::Over,
            offset_mm: None,
        }),
        ..Default::default()
    })
}

/// Marvelous Designer / CLO 3D "Convert to Hole": convert a closed `InternalLine` (`line_id`)
/// inside `panel` into an interior cutout loop in `panel.holes`, removing the consumed internal line.
pub fn convert_internal_line_to_hole(
    panel: &PanelSpecV2,
    line_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    let pos = panel
        .internal_lines
        .iter()
        .position(|l| l.id == line_id)
        .ok_or_else(|| PatternError::InvalidParam {
            param: "line_id".into(),
            reason: format!("internal line '{line_id}' not found on panel '{}'", panel.id),
        })?;
    let mut hole = dedup_loop_preserve_order(&panel.internal_lines[pos].points_2d, 1e-5);
    if hole.len() < 3 || signed_area_2d(&hole).abs() <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: format!("internal line '{line_id}' does not enclose non-zero area"),
        });
    }
    // Verify the hole lies inside the panel outer boundary
    let cx = hole.iter().map(|p| p[0]).sum::<f32>() / (hole.len() as f32);
    let cy = hole.iter().map(|p| p[1]).sum::<f32>() / (hole.len() as f32);
    if !point_in_poly_2d([cx, cy], &panel.outer_loop)
        || !hole.iter().all(|&p| point_in_poly_2d(p, &panel.outer_loop))
    {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: format!("hole '{line_id}' is not strictly inside panel outer_loop"),
        });
    }
    // Standard CW orientation for interior holes
    if signed_area_2d(&hole) > 0.0 {
        hole.reverse();
    }
    let mut out = panel.clone();
    out.internal_lines.remove(pos);
    out.holes.push(hole);
    Ok(out)
}

/// Attach (or update by `id`) a first-class tailoring `NotchSpec` on a named boundary edge.
pub fn add_notch(panel: &PanelSpecV2, notch: NotchSpec) -> Result<PanelSpecV2, PatternError> {
    if notch.id.trim().is_empty() {
        return Err(PatternError::InvalidParam {
            param: "notch.id".into(),
            reason: "must be non-empty".into(),
        });
    }
    if !notch.u.is_finite() || !(0.0..=1.0).contains(&notch.u) {
        return Err(PatternError::InvalidParam {
            param: "notch.u".into(),
            reason: "must be finite and in [0, 1]".into(),
        });
    }
    if !notch.depth_mm.is_finite() || notch.depth_mm <= 0.0 {
        return Err(PatternError::InvalidParam {
            param: "notch.depth_mm".into(),
            reason: "must be finite and > 0".into(),
        });
    }
    if !notch.width_mm.is_finite() || notch.width_mm < 0.0 || notch.count == 0 {
        return Err(PatternError::InvalidParam {
            param: "notch.width_mm/count".into(),
            reason: "width_mm must be >= 0 and count >= 1".into(),
        });
    }
    let edge_exists = panel.named_edges.iter().any(|e| e.name == notch.edge)
        || panel
            .curve_edges
            .iter()
            .any(|ce| ce.name == notch.edge || ce.id == notch.edge);
    if !edge_exists {
        return Err(PatternError::UnknownEdge {
            panel: panel.id.clone(),
            edge: notch.edge,
        });
    }
    let mut out = panel.clone();
    if let Some(existing) = out.notches.iter_mut().find(|n| n.id == notch.id) {
        *existing = notch;
    } else {
        out.notches.push(notch);
    }
    Ok(out)
}

/// True industrial point-wise `(dx, dy)` grading (compatible with ASTM D6673 `.rul` grade rules)
/// with cyclic arc-length interpolation between graded anchors/vertices, updating `outer_loop`,
/// `anchors`, `curve_edges`, `holes`, `internal_lines`, `zones`, and `cut_loop`.
pub fn grade_panel_pointwise(
    panel: &PanelSpecV2,
    rules: &[PointGradeRule],
    size_steps: f32,
) -> Result<PanelSpecV2, PatternError> {
    if !size_steps.is_finite() {
        return Err(PatternError::InvalidParam {
            param: "size_steps".into(),
            reason: "must be finite".into(),
        });
    }
    for r in rules {
        if !r.dx_mm_per_size.is_finite() || !r.dy_mm_per_size.is_finite() {
            return Err(PatternError::InvalidParam {
                param: format!("grade_rule.{}", r.anchor_or_vertex),
                reason: "dx_mm_per_size and dy_mm_per_size must be finite".into(),
            });
        }
    }
    let n = panel.outer_loop.len();
    if n < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "outer_loop requires at least 3 vertices".into(),
        });
    }

    // Helper: interpolate per-vertex displacements around a closed cyclic point list by arc length
    let interpolate_cycle = |pts: &[[f32; 2]], explicit: &HashMap<usize, [f32; 2]>| -> Vec<[f32; 2]> {
        let m = pts.len();
        if explicit.is_empty() {
            return vec![[0.0, 0.0]; m];
        }
        let mut graded_idx: Vec<usize> = explicit.keys().copied().collect();
        graded_idx.sort_unstable();
        if graded_idx.len() == 1 {
            return vec![explicit[&graded_idx[0]]; m];
        }
        let mut deltas = vec![[0.0_f32; 2]; m];
        let k = graded_idx.len();
        for span_i in 0..k {
            let start = graded_idx[span_i];
            let end = graded_idx[(span_i + 1) % k];
            let d_start = explicit[&start];
            let d_end = explicit[&end];

            // Collect ordered cyclic vertices from start to end inclusive
            let mut chain: Vec<usize> = vec![start];
            let mut cur = start;
            for _ in 0..m {
                cur = (cur + 1) % m;
                chain.push(cur);
                if cur == end {
                    break;
                }
            }
            let mut cum = vec![0.0_f32; chain.len()];
            for idx in 1..chain.len() {
                cum[idx] = cum[idx - 1] + dist2d(pts[chain[idx - 1]], pts[chain[idx]]);
            }
            let span_len = cum.last().copied().unwrap_or(0.0).max(1e-8);
            for (pos, &v) in chain.iter().enumerate() {
                let alpha = (cum[pos] / span_len).clamp(0.0, 1.0);
                deltas[v] = [
                    d_start[0] + alpha * (d_end[0] - d_start[0]),
                    d_start[1] + alpha * (d_end[1] - d_start[1]),
                ];
            }
        }
        deltas
    };

    // 1. Resolve explicit displacements on `outer_loop` vertices
    let anchor_pos: HashMap<&str, [f32; 2]> = panel
        .anchors
        .iter()
        .map(|a| (a.id.as_str(), a.pos))
        .collect();
    let mut loop_explicit: HashMap<usize, [f32; 2]> = HashMap::new();

    for r in rules {
        let delta = [
            r.dx_mm_per_size * size_steps * 0.001,
            r.dy_mm_per_size * size_steps * 0.001,
        ];
        if let Ok(v_idx) = r.anchor_or_vertex.parse::<usize>() {
            if v_idx < n {
                loop_explicit.insert(v_idx, delta);
            }
        } else if let Some(&apos) = anchor_pos.get(r.anchor_or_vertex.as_str()) {
            // Find matching vertex on outer_loop closest to this anchor
            if let Some((best_i, best_d)) = panel
                .outer_loop
                .iter()
                .enumerate()
                .map(|(i, &p)| (i, dist2d(p, apos)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                && best_d < 5e-3
            {
                loop_explicit.insert(best_i, delta);
            }
        }
    }

    let loop_deltas = interpolate_cycle(&panel.outer_loop, &loop_explicit);
    let new_loop: Vec<[f32; 2]> = panel
        .outer_loop
        .iter()
        .zip(loop_deltas.iter())
        .map(|(&p, &d)| [p[0] + d[0], p[1] + d[1]])
        .collect();

    if signed_area_2d(&new_loop) <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "point-wise grading inverted or collapsed panel".into(),
        });
    }

    // 2. Smooth Shepard IDW interpolation for interior entities (holes, internal lines, zones)
    let eval_interior_delta = |p: [f32; 2]| -> [f32; 2] {
        let mut w_sum = 0.0_f64;
        let mut dx = 0.0_f64;
        let mut dy = 0.0_f64;
        for (&vp, &vd) in panel.outer_loop.iter().zip(loop_deltas.iter()) {
            let d2 = ((p[0] - vp[0]) as f64).powi(2) + ((p[1] - vp[1]) as f64).powi(2);
            if d2 < 1e-12 {
                return vd;
            }
            let w = 1.0 / (d2 + 1e-8);
            w_sum += w;
            dx += w * (vd[0] as f64);
            dy += w * (vd[1] as f64);
        }
        if w_sum > 0.0 {
            [(dx / w_sum) as f32, (dy / w_sum) as f32]
        } else {
            [0.0, 0.0]
        }
    };

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    out.holes = panel
        .holes
        .iter()
        .map(|h| {
            h.iter()
                .map(|&p| {
                    let d = eval_interior_delta(p);
                    [p[0] + d[0], p[1] + d[1]]
                })
                .collect()
        })
        .collect();
    out.internal_lines = panel
        .internal_lines
        .iter()
        .map(|il| InternalLine {
            id: il.id.clone(),
            points_2d: il
                .points_2d
                .iter()
                .map(|&p| {
                    let d = eval_interior_delta(p);
                    [p[0] + d[0], p[1] + d[1]]
                })
                .collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        })
        .collect();
    out.zones = panel
        .zones
        .iter()
        .map(|z| LocalZone {
            polygon_2d: z
                .polygon_2d
                .iter()
                .map(|&p| {
                    let d = eval_interior_delta(p);
                    [p[0] + d[0], p[1] + d[1]]
                })
                .collect(),
            ..z.clone()
        })
        .collect();

    // 3. Synchronize B-Rep `anchors` and `curve_edges` control points if present
    if !panel.anchors.is_empty() {
        // Order anchors around the curve_edges cycle when available
        let mut ordered_anchor_ids: Vec<String> = Vec::with_capacity(panel.anchors.len());
        let mut seen_a: HashSet<&str> = HashSet::new();
        for ce in &panel.curve_edges {
            if seen_a.insert(ce.start_anchor.as_str()) {
                ordered_anchor_ids.push(ce.start_anchor.clone());
            }
        }
        for a in &panel.anchors {
            if seen_a.insert(a.id.as_str()) {
                ordered_anchor_ids.push(a.id.clone());
            }
        }
        let anchor_by_id: HashMap<&str, [f32; 2]> = panel
            .anchors
            .iter()
            .map(|a| (a.id.as_str(), a.pos))
            .collect();
        let ordered_pts: Vec<[f32; 2]> = ordered_anchor_ids
            .iter()
            .map(|id| anchor_by_id[id.as_str()])
            .collect();

        let mut anchor_explicit: HashMap<usize, [f32; 2]> = HashMap::new();
        for r in rules {
            let delta = [
                r.dx_mm_per_size * size_steps * 0.001,
                r.dy_mm_per_size * size_steps * 0.001,
            ];
            if let Some(pos) = ordered_anchor_ids.iter().position(|id| id == &r.anchor_or_vertex) {
                anchor_explicit.insert(pos, delta);
            } else if let Ok(v_idx) = r.anchor_or_vertex.parse::<usize>()
                && v_idx < panel.outer_loop.len()
            {
                let vp = panel.outer_loop[v_idx];
                if let Some((pos, best_d)) = ordered_pts
                    .iter()
                    .enumerate()
                    .map(|(i, &ap)| (i, dist2d(ap, vp)))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    && best_d < 5e-3
                {
                    anchor_explicit.insert(pos, delta);
                }
            }
        }

        let anchor_deltas = interpolate_cycle(&ordered_pts, &anchor_explicit);
        let delta_by_anchor: HashMap<&str, [f32; 2]> = ordered_anchor_ids
            .iter()
            .zip(anchor_deltas.iter())
            .map(|(id, &d)| (id.as_str(), d))
            .collect();

        for a in &mut out.anchors {
            if let Some(&d) = delta_by_anchor.get(a.id.as_str()) {
                a.pos = [a.pos[0] + d[0], a.pos[1] + d[1]];
            }
        }

        // Proportionally shift Bezier control handles by chord-projected endpoint deltas
        let chord_proj = |p: [f32; 2], p0: [f32; 2], p1: [f32; 2]| -> f32 {
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let len2 = dx * dx + dy * dy;
            if len2 < 1e-10 {
                return 0.5;
            }
            (((p[0] - p0[0]) * dx + (p[1] - p0[1]) * dy) / len2).clamp(0.0, 1.0)
        };

        for ce in &mut out.curve_edges {
            let p0 = anchor_by_id
                .get(ce.start_anchor.as_str())
                .copied()
                .unwrap_or([0.0, 0.0]);
            let p1 = anchor_by_id
                .get(ce.end_anchor.as_str())
                .copied()
                .unwrap_or([0.0, 0.0]);
            let d0 = delta_by_anchor
                .get(ce.start_anchor.as_str())
                .copied()
                .unwrap_or([0.0, 0.0]);
            let d1 = delta_by_anchor
                .get(ce.end_anchor.as_str())
                .copied()
                .unwrap_or([0.0, 0.0]);
            match &mut ce.curve {
                CurveSegmentKind::Line | CurveSegmentKind::Arc { .. } => {}
                CurveSegmentKind::QuadraticBezier { ctrl } => {
                    let t = chord_proj(*ctrl, p0, p1);
                    ctrl[0] += d0[0] + t * (d1[0] - d0[0]);
                    ctrl[1] += d0[1] + t * (d1[1] - d0[1]);
                }
                CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
                    let t1 = chord_proj(*ctrl1, p0, p1);
                    ctrl1[0] += d0[0] + t1 * (d1[0] - d0[0]);
                    ctrl1[1] += d0[1] + t1 * (d1[1] - d0[1]);
                    let t2 = chord_proj(*ctrl2, p0, p1);
                    ctrl2[0] += d0[0] + t2 * (d1[0] - d0[0]);
                    ctrl2[1] += d0[1] + t2 * (d1[1] - d0[1]);
                }
            }
        }
    }

    if !rules.is_empty() {
        out.grading_rules = rules.to_vec();
    }
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }

    Ok(out)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PleatKind {
    Knife,
    Box,
    Inverted,
}

/// Marvelous Designer "Pleats Fold" panel generator: produces the full unfolded pleat width
/// plus alternating mountain (`355 deg`) and valley (`5 deg`) internal fold lines.
#[allow(clippy::too_many_arguments)]
pub fn generate_pleats(
    panel_id: &str,
    finished_width_m: f32,
    height_m: f32,
    pleat_kind: PleatKind,
    pleat_count: usize,
    pleat_depth_m: f32,
    fabric: &str,
    pd_mm: f32,
) -> Result<PanelSpecV2, PatternError> {
    if finished_width_m <= 0.02 || height_m <= 0.02 || pleat_count == 0 || pleat_depth_m <= 0.002 {
        return Err(PatternError::InvalidParam {
            param: "pleat_dims".into(),
            reason: "invalid finished width, height, count, or depth".into(),
        });
    }
    let intake_per_pleat = match pleat_kind {
        PleatKind::Knife => 2.0 * pleat_depth_m,
        PleatKind::Box | PleatKind::Inverted => 4.0 * pleat_depth_m,
    };
    let total_w = finished_width_m + intake_per_pleat * (pleat_count as f32);
    let half_w = 0.5 * total_w;
    let outer_loop = vec![
        [-half_w, 0.0],
        [half_w, 0.0],
        [half_w, height_m],
        [-half_w, height_m],
    ];
    let named_edges = vec![
        NamedEdge { name: "hem".into(), vertex_indices: vec![0, 1] },
        NamedEdge { name: "side_right".into(), vertex_indices: vec![1, 2] },
        NamedEdge { name: "waist".into(), vertex_indices: vec![2, 3] },
        NamedEdge { name: "side_left".into(), vertex_indices: vec![3, 0] },
    ];

    let mut internal_lines = Vec::new();
    let pitch = total_w / (pleat_count as f32);
    for p in 0..pleat_count {
        let x_base = -half_w + (p as f32 + 0.5) * pitch;
        match pleat_kind {
            PleatKind::Knife => {
                internal_lines.push(InternalLine {
                    id: format!("pleat_{p}_outer"),
                    points_2d: vec![[x_base - 0.5 * pleat_depth_m, 0.0], [x_base - 0.5 * pleat_depth_m, height_m]],
                    fold_angle_deg: Some(355.0),
                    fold_strength: 80.0,
                });
                internal_lines.push(InternalLine {
                    id: format!("pleat_{p}_inner"),
                    points_2d: vec![[x_base + 0.5 * pleat_depth_m, 0.0], [x_base + 0.5 * pleat_depth_m, height_m]],
                    fold_angle_deg: Some(5.0),
                    fold_strength: 80.0,
                });
            }
            PleatKind::Box | PleatKind::Inverted => {
                let (a_outer, a_inner) = if pleat_kind == PleatKind::Box {
                    (355.0, 5.0)
                } else {
                    (5.0, 355.0)
                };
                for (tag, dx, ang) in [
                    ("l_outer", -pleat_depth_m, a_outer),
                    ("l_inner", -0.35 * pleat_depth_m, a_inner),
                    ("r_inner", 0.35 * pleat_depth_m, a_inner),
                    ("r_outer", pleat_depth_m, a_outer),
                ] {
                    internal_lines.push(InternalLine {
                        id: format!("pleat_{p}_{tag}"),
                        points_2d: vec![[x_base + dx, 0.0], [x_base + dx, height_m]],
                        fold_angle_deg: Some(ang),
                        fold_strength: 80.0,
                    });
                }
            }
        }
    }

    Ok(PanelSpecV2 {
        id: panel_id.into(),
        fabric: fabric.into(),
        layer: 0,
        grain_deg: 0.0,
        particle_distance_mm: pd_mm,
        mesh_mode: garment_ir::MeshMode::QuadAligned,
        outer_loop,
        named_edges,
        holes: vec![],
        internal_lines,
        zones: vec![],
        local_refinements: vec![],
        arrange: None,
        ..Default::default()
    })
}

/// Rule-based pattern grading deltas per size step (`XS=-2, S=-1, M=0, L=+1, XL=+2`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradingRules {
    /// Width growth per size step in meters (e.g. `0.02` = +2 cm per half-panel girth).
    pub width_step_m: f32,
    /// Length growth per size step in meters (e.g. `0.015` = +1.5 cm per size).
    pub length_step_m: f32,
}

impl Default for GradingRules {
    fn default() -> Self {
        Self {
            width_step_m: 0.02,
            length_step_m: 0.015,
        }
    }
}

/// Proportionally grade a panel by `size_steps` around its centroid (preserving holes & internal lines).
pub fn grade_panel_by_rules(
    panel: &PanelSpecV2,
    size_steps: f32,
    rules: &GradingRules,
) -> Result<PanelSpecV2, PatternError> {
    if !size_steps.is_finite() {
        return Err(PatternError::InvalidParam {
            param: "size_steps".into(),
            reason: "must be finite".into(),
        });
    }
    let min_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    let min_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    let w = (max_x - min_x).max(1e-4);
    let h = (max_y - min_y).max(1e-4);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    let sx = ((w + size_steps * rules.width_step_m) / w).max(0.5);
    let sy = ((h + size_steps * rules.length_step_m) / h).max(0.5);
    let xform = |p: [f32; 2]| -> [f32; 2] { [cx + (p[0] - cx) * sx, cy + (p[1] - cy) * sy] };

    let mut out = panel.clone();
    out.outer_loop = panel.outer_loop.iter().map(|&p| xform(p)).collect();
    out.holes = panel.holes.iter().map(|hl| hl.iter().map(|&p| xform(p)).collect()).collect();
    out.internal_lines = panel
        .internal_lines
        .iter()
        .map(|il| InternalLine {
            id: il.id.clone(),
            points_2d: il.points_2d.iter().map(|&p| xform(p)).collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        })
        .collect();
    if out.seam_allowance_default_mm > 0.0 || !panel.cut_loop.is_empty() {
        out.cut_loop = compute_non_destructive_cut_loop(&out)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep::tessellate_brep_to_sew_loop;
    use garment_ir::{AnchorPoint2D, CurveEdge, NotchShape};

    fn make_rect_panel(id: &str, w: f32, h: f32) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
            outer_loop: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            named_edges: vec![
                NamedEdge { name: "bottom".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "right".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "top".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "left".into(), vertex_indices: vec![3, 0] },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn offset_polygon_clips_sharp_concave_bowtie() {
        // Concave L-shape with a short 2 cm bevel edge inside the reflex corner
        let concave = vec![
            [0.0, 0.0],
            [0.50, 0.0],
            [0.50, 0.25],
            [0.27, 0.25],
            [0.25, 0.27],
            [0.25, 0.50],
            [0.0, 0.50],
        ];
        // Large 5 cm outward offset exceeds the 2.8 cm concave bevel and would bowtie without clipping
        let off = offset_polygon_miter(&concave, 0.05, 3.5).expect("clipped offset");
        assert!(signed_area_2d(&off) > signed_area_2d(&concave));
        assert!(
            !has_self_intersections(&off),
            "concave offset must have zero self-intersections: {off:?}"
        );

        // Deep narrow V-notch at top edge (width 2 cm, depth 8 cm) with 4 cm outward offset
        let notched = vec![
            [0.0, 0.0],
            [0.40, 0.0],
            [0.40, 0.40],
            [0.21, 0.40],
            [0.20, 0.32],
            [0.19, 0.40],
            [0.0, 0.40],
        ];
        let off_n = offset_polygon_miter(&notched, 0.04, 3.5).expect("notched clipped offset");
        assert!(signed_area_2d(&off_n) > signed_area_2d(&notched));
        assert!(
            !has_self_intersections(&off_n),
            "V-notched offset must have zero self-intersections: {off_n:?}"
        );
    }

    #[test]
    fn add_and_set_seam_allowance_are_non_destructive() {
        let rect = make_rect_panel("front", 0.30, 0.40);
        let sew_area = signed_area_2d(&rect.outer_loop);

        let with_sa = add_seam_allowance(&rect, 0.015).expect("add_seam_allowance");
        assert_eq!(with_sa.outer_loop, rect.outer_loop, "Sew Line must never be mutated");
        assert!((signed_area_2d(&with_sa.outer_loop) - sew_area).abs() < 1e-9);
        assert!((with_sa.seam_allowance_default_mm - 15.0).abs() < 1e-4);
        let expected_cut_area = (0.30 + 0.03) * (0.40 + 0.03);
        assert!((signed_area_2d(&with_sa.cut_loop) - expected_cut_area).abs() < 1e-4);

        // Per-edge hem allowance = 30 mm (while other 3 edges stay 15 mm)
        let with_hem = set_edge_seam_allowance(&with_sa, "bottom", 30.0).expect("set_edge_seam_allowance");
        assert_eq!(with_hem.outer_loop, rect.outer_loop);
        let expected_hem_area = (0.30 + 0.03) * (0.40 + 0.015 + 0.030);
        assert!((signed_area_2d(&with_hem.cut_loop) - expected_hem_area).abs() < 1e-4);
        assert!(!has_self_intersections(&with_hem.cut_loop));
    }

    #[test]
    fn cut_by_polyline_preserves_edges_notches_internal_lines_and_remap() {
        let mut rect = make_rect_panel("bodice", 0.40, 0.50);
        rect = add_notch(
            &rect,
            NotchSpec {
                id: "n_bot_l".into(),
                edge: "bottom".into(),
                u: 0.25,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::Slit,
            },
        )
        .unwrap();
        rect = add_notch(
            &rect,
            NotchSpec {
                id: "n_bot_r".into(),
                edge: "bottom".into(),
                u: 0.75,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::VNotch,
            },
        )
        .unwrap();
        rect.internal_lines.push(InternalLine {
            id: "bust_line".into(),
            points_2d: vec![[0.05, 0.25], [0.35, 0.25]],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });

        // Curved/bent 3-point princess-seam cut polyline across bodice
        let cut_poly = vec![[0.20, -0.05], [0.23, 0.25], [0.20, 0.55]];
        let (pa, pb, seam, report) = cut_panel_by_polyline_with_remap(
            &rect,
            &cut_poly,
            "bodice_l",
            "bodice_r",
            "princess_seam",
            true,
        )
        .expect("cut_panel_by_polyline_with_remap");

        assert!(seam.is_some());
        let orig_area = signed_area_2d(&rect.outer_loop);
        let sum_area = signed_area_2d(&pa.outer_loop) + signed_area_2d(&pb.outer_loop);
        assert!((sum_area - orig_area).abs() < 1e-5);

        // Unsplit edge names preserved; split edge names become _a / _b
        assert!(pa.named_edges.iter().any(|e| e.name == "left"));
        assert!(pa.named_edges.iter().any(|e| e.name == "bottom_a"));
        assert!(pa.named_edges.iter().any(|e| e.name == "top_a"));
        assert!(pa.named_edges.iter().any(|e| e.name == "cut_edge"));
        assert!(pb.named_edges.iter().any(|e| e.name == "right"));
        assert!(pb.named_edges.iter().any(|e| e.name == "bottom_b"));
        assert!(pb.named_edges.iter().any(|e| e.name == "top_b"));
        assert!(pb.named_edges.iter().any(|e| e.name == "cut_edge"));

        // Segment [0.20, -0.05] -> [0.23, 0.25] crosses y=0 at x = 0.205
        // Notches at x=0.10 and x=0.30 rescale exactly onto [0, 0.205] and [0.205, 0.40]
        assert_eq!(pa.notches.len(), 1);
        assert_eq!(pa.notches[0].edge, "bottom_a");
        assert!((pa.notches[0].u - (0.10 / 0.205)).abs() < 1e-3);
        assert_eq!(pb.notches.len(), 1);
        assert_eq!(pb.notches[0].edge, "bottom_b");
        assert!((pb.notches[0].u - ((0.30 - 0.205) / (0.40 - 0.205))).abs() < 1e-3);

        // Internal line clipped cleanly into both halves
        assert_eq!(pa.internal_lines.len(), 1);
        assert_eq!(pb.internal_lines.len(), 1);
        assert!(report.remapped_edges.len() >= 6);
    }

    #[test]
    fn add_edge_dart_shifts_all_downstream_edges_and_notches() {
        let mut rect = make_rect_panel("front", 0.30, 0.40);
        rect = add_notch(
            &rect,
            NotchSpec {
                id: "n_low".into(),
                edge: "bottom".into(),
                u: 0.15,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::Slit,
            },
        )
        .unwrap();
        rect = add_notch(
            &rect,
            NotchSpec {
                id: "n_side".into(),
                edge: "right".into(),
                u: 0.5,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::Slit,
            },
        )
        .unwrap();

        let (darted, seam, report) =
            add_edge_dart_with_remap(&rect, "bottom", 0.5, 0.04, 0.12, "waist_dart")
                .expect("add_edge_dart_with_remap");
        assert_eq!(seam.side_m[0].edge, "waist_dart_leg_a");
        assert!(!report.remapped_edges.is_empty());

        // Verify EVERY named_edge has valid in-bounds indices and exact expected geometry
        for ne in &darted.named_edges {
            let (_, pts) = extract_named_edge_points(&darted, &ne.name).expect("valid edge indices");
            assert!(polyline_arc_length(&pts) > 1e-4, "edge {} collapsed", ne.name);
        }
        // Check downstream "right", "top", "left" coordinates were NOT corrupted
        let (_, right_pts) = extract_named_edge_points(&darted, "right").unwrap();
        assert!(dist2d(right_pts[0], [0.30, 0.0]) < 1e-5);
        assert!(dist2d(right_pts[1], [0.30, 0.40]) < 1e-5);
        let (_, left_pts) = extract_named_edge_points(&darted, "left").unwrap();
        assert!(dist2d(left_pts[0], [0.0, 0.40]) < 1e-5);
        assert!(dist2d(left_pts[1], [0.0, 0.0]) < 1e-5);

        // Notch on bottom at u=0.15 remapped to bottom_a; side notch stayed on right
        let n_low = darted.notches.iter().find(|n| n.id == "n_low").unwrap();
        assert_eq!(n_low.edge, "bottom_a");
        let n_side = darted.notches.iter().find(|n| n.id == "n_side").unwrap();
        assert_eq!(n_side.edge, "right");
    }

    #[test]
    fn rotate_dart_and_slash_and_spread_preserve_topology() {
        let rect = make_rect_panel("bodice", 0.30, 0.44);
        let (darted, _) = add_edge_dart(&rect, "bottom", 0.5, 0.04, 0.14, "waist_dart").unwrap();
        let (rotated, deg, rot_rep) = rotate_dart_with_remap(
            &darted,
            "waist_dart_leg_a",
            "waist_dart_leg_b",
            [0.15, 0.16],
            "right",
            0.5,
        )
        .expect("rotate_dart_with_remap");
        assert!(deg > 10.0);
        assert!(rotated.named_edges.iter().any(|e| e.name == "top"));
        assert!(rotated.named_edges.iter().any(|e| e.name == "left"));
        assert!(rotated.named_edges.iter().any(|e| e.name == "right_a"));
        assert!(rotated.named_edges.iter().any(|e| e.name == "right_dart_leg_a"));
        assert!(rotated.named_edges.iter().any(|e| e.name == "right_b"));
        assert_eq!(rot_rep.removed_edges.len(), 2);
        for ne in &rotated.named_edges {
            let (_, pts) = extract_named_edge_points(&rotated, &ne.name).unwrap();
            assert!(pts.len() >= 2);
        }

        // True boundary-splitting slash_and_spread (Pivot & Parallel)
        let (flared, flare_rep) = slash_and_spread_with_remap(
            &rect,
            "bottom",
            0.5,
            [0.15, 0.44],
            20.0,
            SpreadMode::PivotAngleDeg,
        )
        .expect("slash_and_spread pivot");
        assert!(flared.outer_loop.len() > rect.outer_loop.len(), "boundary must be split at slash_pt");
        assert!(signed_area_2d(&flared.outer_loop) > signed_area_2d(&rect.outer_loop));
        assert!(!has_self_intersections(&flared.outer_loop));
        assert_eq!(flare_rep.remapped_edges.len(), 4);
        for ne in &flared.named_edges {
            extract_named_edge_points(&flared, &ne.name).expect("valid edge after flare");
        }

        let (gathered, _) = slash_and_spread_with_remap(
            &rect,
            "bottom",
            0.5,
            [0.15, 0.44],
            0.06,
            SpreadMode::ParallelMeters,
        )
        .expect("slash_and_spread parallel");
        let expected_area = (0.30 + 0.06) * 0.44;
        assert!((signed_area_2d(&gathered.outer_loop) - expected_area).abs() < 1e-4);
    }

    #[test]
    fn trace_internal_shape_convert_to_hole_and_pointwise_grading() {
        let mut bodice = make_rect_panel("bodice", 0.40, 0.50);
        // Add a closed rectangular pocket internal line
        bodice.internal_lines.push(InternalLine {
            id: "pocket_outline".into(),
            points_2d: vec![
                [0.10, 0.10],
                [0.24, 0.10],
                [0.24, 0.25],
                [0.10, 0.25],
                [0.10, 0.10],
            ],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });

        let pocket = trace_internal_shape(&bodice, &["pocket_outline".into()], "patch_pocket")
            .expect("trace_internal_shape");
        assert!((signed_area_2d(&pocket.outer_loop) - (0.14 * 0.15)).abs() < 1e-5);
        assert!(matches!(pocket.arrange, Some(ArrangeSpecV2::Superimpose { .. })));

        let with_hole =
            convert_internal_line_to_hole(&bodice, "pocket_outline").expect("convert_to_hole");
        assert_eq!(with_hole.holes.len(), 1);
        assert!(with_hole.internal_lines.is_empty());
        assert!(signed_area_2d(&with_hole.holes[0]) < 0.0);

        // Point-wise ASTM D6673 grading on a B-Rep curved panel
        let mut brep_panel = PanelSpecV2 {
            id: "graded_front".into(),
            anchors: vec![
                AnchorPoint2D { id: "cf_hem".into(), pos: [0.0, 0.0], corner: true },
                AnchorPoint2D { id: "side_hem".into(), pos: [0.25, 0.0], corner: true },
                AnchorPoint2D { id: "armhole".into(), pos: [0.25, 0.40], corner: true },
                AnchorPoint2D { id: "neck".into(), pos: [0.0, 0.40], corner: true },
            ],
            curve_edges: vec![
                CurveEdge {
                    id: "e0".into(),
                    name: "hem".into(),
                    start_anchor: "cf_hem".into(),
                    end_anchor: "side_hem".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 15.0,
                },
                CurveEdge {
                    id: "e1".into(),
                    name: "side".into(),
                    start_anchor: "side_hem".into(),
                    end_anchor: "armhole".into(),
                    curve: CurveSegmentKind::QuadraticBezier { ctrl: [0.27, 0.20] },
                    seam_allowance_mm: 12.0,
                },
                CurveEdge {
                    id: "e2".into(),
                    name: "top".into(),
                    start_anchor: "armhole".into(),
                    end_anchor: "neck".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 10.0,
                },
                CurveEdge {
                    id: "e3".into(),
                    name: "cf".into(),
                    start_anchor: "neck".into(),
                    end_anchor: "cf_hem".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 10.0,
                },
            ],
            ..Default::default()
        };
        tessellate_brep_to_sew_loop(&mut brep_panel, 0.002).unwrap();

        let rules = vec![
            PointGradeRule { anchor_or_vertex: "cf_hem".into(), dx_mm_per_size: 0.0, dy_mm_per_size: 0.0 },
            PointGradeRule { anchor_or_vertex: "side_hem".into(), dx_mm_per_size: 10.0, dy_mm_per_size: 0.0 },
            PointGradeRule { anchor_or_vertex: "armhole".into(), dx_mm_per_size: 12.0, dy_mm_per_size: 8.0 },
            PointGradeRule { anchor_or_vertex: "neck".into(), dx_mm_per_size: 0.0, dy_mm_per_size: 6.0 },
        ];
        let graded = grade_panel_pointwise(&brep_panel, &rules, 2.0).expect("grade_panel_pointwise");
        assert!(signed_area_2d(&graded.outer_loop) > signed_area_2d(&brep_panel.outer_loop));
        // Anchor armhole moved by (+24mm, +16mm)
        let arm = graded.anchors.iter().find(|a| a.id == "armhole").unwrap();
        assert!((arm.pos[0] - 0.274).abs() < 1e-4);
        assert!((arm.pos[1] - 0.416).abs() < 1e-4);
        // QuadraticBezier ctrl point also moved smoothly outward
        if let CurveSegmentKind::QuadraticBezier { ctrl } = graded.curve_edges[1].curve {
            assert!(ctrl[0] > 0.285 && ctrl[1] > 0.205);
        } else {
            panic!("expected QuadraticBezier on edge 1");
        }
    }
}
