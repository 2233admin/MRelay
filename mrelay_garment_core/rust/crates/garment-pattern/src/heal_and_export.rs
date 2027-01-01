//! v0.4.0 Dirty DXF Pattern Healing, Layer Clone, Topstitch Geometry, 0–1 UV Packing, and Watertight Thick OBJ Extrusion.
//!
//! Provides:
//! - `heal_raw_polygon`: deduplication, open-gap closing, micro-edge removal, optional RDP simplification,
//!   CCW winding enforcement, and self-intersection/bowtie clipping.
//! - `import_dirty_dxf_with_heal`: robust parser for messy real-world DXFs with arbitrary layer names,
//!   loose `LINE`/`ARC`/`SPLINE` chaining, `LWPOLYLINE`/`POLYLINE` bulges, `CIRCLE`, unit auto-inference,
//!   concentric Cut/Sew separation, and semantic edge naming.
//! - `layer_clone_panel`: Marvelous Designer Layer Clone Under / Over preserving 2D geometry and seam linkage.
//! - `generate_topstitch_polylines`: inward normal offset single/multi-row dashed stitch polylines.
//! - `pack_panel_uvs`: metric-preserving shelf/skyline 2D bin packing into `[0, 1]^2` with zero overlap.
//! - `export_thick_obj`: watertight manifold double-sided shell + boundary rim extrusion with consistent outward normals.

use crate::PatternError;
use crate::curve::{dist2d, extract_named_edge_points, polyline_arc_length, sample_polyline_at_u};
use crate::ops::{point_in_poly_2d, signed_area_2d};
use garment_ir::{
    ArrangeSpecV2, BvGroup, MeshMode, NamedEdge, PanelSpecV2, PanelUvTransform, RawHealReport,
    SuperimposeMode, TopstitchSpec, UvPackResult,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Per-polygon healing statistics returned by [`heal_raw_polygon`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PolygonHealStats {
    pub dedup_vertices: usize,
    pub closed_gaps: usize,
    pub removed_micro_edges: usize,
    pub fixed_winding: bool,
    pub clipped_bowties: usize,
    pub simplified_vertices: usize,
}

#[inline]
fn dist_2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Exact f64 2D segment-segment intersection returning `(t_ab, t_cd, point)` in `[0, 1]^2`.
fn seg_intersect_2d(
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

fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-14 {
        return dist_2d(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let proj = [a[0] + t * dx, a[1] + t * dy];
    dist_2d(p, proj)
}

fn point_to_polygon_boundary_dist(p: [f32; 2], poly: &[[f32; 2]]) -> f32 {
    let n = poly.len();
    if n == 0 {
        return f32::INFINITY;
    }
    let mut best = f32::INFINITY;
    for i in 0..n {
        let d = point_to_segment_dist(p, poly[i], poly[(i + 1) % n]);
        if d < best {
            best = d;
        }
    }
    best
}

fn rdp_open_recursive(pts: &[[f32; 2]], eps: f32, keep: &mut [bool], i0: usize, i1: usize) {
    if i1 <= i0 + 1 {
        return;
    }
    let a = pts[i0];
    let b = pts[i1];
    let mut max_d = 0.0_f32;
    let mut max_idx = i0;
    for (idx, &p) in pts.iter().enumerate().take(i1).skip(i0 + 1) {
        let d = point_to_segment_dist(p, a, b);
        if d > max_d {
            max_d = d;
            max_idx = idx;
        }
    }
    if max_d > eps {
        keep[max_idx] = true;
        rdp_open_recursive(pts, eps, keep, i0, max_idx);
        rdp_open_recursive(pts, eps, keep, max_idx, i1);
    }
}

/// Closed-loop Ramer-Douglas-Peucker simplification preserving dominant corners.
fn simplify_closed_rdp(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    let n = pts.len();
    if n <= 3 || eps <= 0.0 {
        return pts.to_vec();
    }
    // Split closed loop at the farthest pair of vertices (i_a, i_b) so endpoints are guaranteed corners.
    let mut i_a = 0usize;
    let mut i_b = n / 2;
    let mut best_d2 = -1.0_f32;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pts[j][0] - pts[i][0];
            let dy = pts[j][1] - pts[i][1];
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                i_a = i;
                i_b = j;
            }
        }
    }

    // Arc 1: i_a ..= i_b
    let mut arc1: Vec<[f32; 2]> = Vec::with_capacity(i_b - i_a + 1);
    arc1.extend_from_slice(&pts[i_a..=i_b]);
    let mut keep1 = vec![false; arc1.len()];
    keep1[0] = true;
    keep1[arc1.len() - 1] = true;
    rdp_open_recursive(&arc1, eps, &mut keep1, 0, arc1.len() - 1);

    // Arc 2: i_b .. n, 0 ..= i_a
    let mut arc2: Vec<[f32; 2]> = Vec::with_capacity(n - i_b + i_a + 1);
    arc2.extend_from_slice(&pts[i_b..n]);
    arc2.extend_from_slice(&pts[0..=i_a]);
    let mut keep2 = vec![false; arc2.len()];
    keep2[0] = true;
    keep2[arc2.len() - 1] = true;
    rdp_open_recursive(&arc2, eps, &mut keep2, 0, arc2.len() - 1);

    let mut out = Vec::with_capacity(n);
    for (idx, &p) in arc1.iter().enumerate() {
        if keep1[idx] {
            out.push(p);
        }
    }
    for (idx, &p) in arc2.iter().enumerate().take(arc2.len() - 1).skip(1) {
        if keep2[idx] {
            out.push(p);
        }
    }

    if out.len() < 3 {
        pts.to_vec()
    } else {
        out
    }
}

/// Heal a raw 2D polygon loop:
/// 1. Filter non-finite points & deduplicate coincident vertices.
/// 2. Close small open gaps (`<= gap_tol_m`).
/// 3. Remove degenerate micro-edges (`< micro_edge_m`) and foldback spikes.
/// 4. Optionally apply closed-loop Ramer-Douglas-Peucker simplification (`rdp_eps_m > 0`).
/// 5. Enforce counter-clockwise (CCW) outer loop orientation.
/// 6. Clip self-intersecting edges / bowties keeping the dominant positive-area loop.
pub fn heal_raw_polygon(
    pts: &[[f32; 2]],
    gap_tol_m: f32,
    micro_edge_m: f32,
    rdp_eps_m: f32,
) -> Result<(Vec<[f32; 2]>, PolygonHealStats), String> {
    let finite: Vec<[f32; 2]> = pts
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    if finite.len() < 3 {
        return Err("raw polygon has fewer than 3 finite vertices".into());
    }

    let mut stats = PolygonHealStats::default();
    let dedup_eps = 1e-5_f32;
    let gap_tol = gap_tol_m.max(0.0);
    let micro_tol = micro_edge_m.max(1e-5);

    // 1. Deduplicate consecutive coincident points
    let mut poly: Vec<[f32; 2]> = Vec::with_capacity(finite.len());
    for &p in &finite {
        if let Some(&last) = poly.last()
            && dist_2d(p, last) <= dedup_eps
        {
            stats.dedup_vertices += 1;
            continue;
        }
        poly.push(p);
    }

    // Check closing duplicate vs small open closing gap
    if poly.len() >= 3 {
        let close_d = dist_2d(poly[0], *poly.last().unwrap());
        if close_d <= dedup_eps {
            poly.pop();
            stats.dedup_vertices += 1;
        } else if gap_tol > dedup_eps && close_d <= gap_tol {
            // Snap the open tail onto the head to close the micro-gap
            poly.pop();
            stats.closed_gaps += 1;
        }
    }

    if poly.len() < 3 {
        return Err("polygon collapsed below 3 vertices after deduplication".into());
    }

    // 2. Remove degenerate micro-edges (< micro_tol) and foldback spikes iteratively
    let mut changed = true;
    let mut guard = 0usize;
    while changed && poly.len() > 3 && guard < 10_000 {
        changed = false;
        guard += 1;
        let n = poly.len();
        let mut i = 0;
        while i < n && poly.len() > 3 {
            let cur_n = poly.len();
            let a = poly[i % cur_n];
            let b = poly[(i + 1) % cur_n];
            if dist_2d(a, b) < micro_tol {
                let remove_idx = (i + 1) % cur_n;
                poly.remove(remove_idx);
                stats.removed_micro_edges += 1;
                changed = true;
                break;
            }
            // Also detect 180° foldback zero-area spikes: prev -> a -> b with tiny perpendicular offset
            let prev = poly[(i + cur_n - 1) % cur_n];
            let v1x = a[0] - prev[0];
            let v1y = a[1] - prev[1];
            let v2x = b[0] - a[0];
            let v2y = b[1] - a[1];
            let l1 = v1x.hypot(v1y);
            let l2 = v2x.hypot(v2y);
            if l1 > 1e-9 && l2 > 1e-9 {
                let cos_ang = (v1x * v2x + v1y * v2y) / (l1 * l2);
                if cos_ang < -0.9995 {
                    poly.remove(i % cur_n);
                    stats.removed_micro_edges += 1;
                    changed = true;
                    break;
                }
            }
            i += 1;
        }
    }

    if poly.len() < 3 {
        return Err("polygon collapsed below 3 vertices after micro-edge removal".into());
    }

    // 3. Optional RDP simplification
    if rdp_eps_m > 0.0 && poly.len() > 4 {
        let before = poly.len();
        let simp = simplify_closed_rdp(&poly, rdp_eps_m);
        if simp.len() >= 3 && simp.len() < before {
            stats.simplified_vertices += before - simp.len();
            poly = simp;
        }
    }

    // 4. Enforce CCW winding
    if signed_area_2d(&poly) < 0.0 {
        poly.reverse();
        stats.fixed_winding = true;
    }

    // 5. Clip self-intersections / bowties iteratively
    let max_clip_iters = (poly.len() * 6).max(32);
    for _ in 0..max_clip_iters {
        let n = poly.len();
        if n < 4 {
            break;
        }
        let mut crossing: Option<(usize, usize, [f32; 2])> = None;
        'outer: for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = poly[j];
                let d = poly[(j + 1) % n];
                if let Some((t, u, pt)) = seg_intersect_2d(a, b, c, d) {
                    let is_interior = (t > 1e-5 && t < 1.0 - 1e-5) || (u > 1e-5 && u < 1.0 - 1e-5);
                    if is_interior {
                        crossing = Some((i, j, pt));
                        break 'outer;
                    }
                }
            }
        }

        let Some((i, j, xpt)) = crossing else {
            break;
        };

        let mut loop1 = Vec::with_capacity(j - i + 1);
        loop1.push(xpt);
        loop1.extend_from_slice(&poly[(i + 1)..=j]);
        loop1 = dedup_consecutive(&loop1, dedup_eps);

        let mut loop2 = Vec::with_capacity(n - (j - i) + 1);
        loop2.push(xpt);
        if j + 1 < n {
            loop2.extend_from_slice(&poly[(j + 1)..n]);
        }
        loop2.extend_from_slice(&poly[0..=i]);
        loop2 = dedup_consecutive(&loop2, dedup_eps);

        let a1 = signed_area_2d(&loop1).abs();
        let a2 = signed_area_2d(&loop2).abs();
        poly = if a1 >= a2 { loop1 } else { loop2 };
        if signed_area_2d(&poly) < 0.0 {
            poly.reverse();
        }
        stats.clipped_bowties += 1;
    }

    // Final micro-edge cleanup after clipping
    let mut i = 0;
    while i < poly.len() && poly.len() > 3 {
        let next = (i + 1) % poly.len();
        if dist_2d(poly[i], poly[next]) < micro_tol {
            poly.remove(next);
            stats.removed_micro_edges += 1;
        } else {
            i += 1;
        }
    }

    if signed_area_2d(&poly) < 0.0 {
        poly.reverse();
    }

    if poly.len() < 3 || signed_area_2d(&poly) <= 1e-8 {
        return Err("healed polygon is degenerate (area <= 1e-8 m^2 or < 3 vertices)".into());
    }

    Ok((poly, stats))
}

fn dedup_consecutive(pts: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if out.last().is_none_or(|&q| dist_2d(p, q) > eps) {
            out.push(p);
        }
    }
    if out.len() > 2 && dist_2d(out[0], *out.last().unwrap()) <= eps {
        out.pop();
    }
    out
}

// ============================================================================
// Dirty DXF Raw Parser & Healer
// ============================================================================

#[derive(Debug, Clone)]
struct RawDxfStroke {
    layer: String,
    points: Vec<[f32; 2]>,
    closed: bool,
}

#[derive(Debug, Clone)]
struct RawDxfText {
    pos: [f32; 2],
    text: String,
}

#[derive(Debug, Clone, Default)]
struct RawDxfBlock {
    strokes: Vec<RawDxfStroke>,
    texts: Vec<RawDxfText>,
}

#[derive(Debug, Clone)]
struct RawDxfInsert {
    block_name: String,
    x: f32,
    y: f32,
    sx: f32,
    sy: f32,
    rot_deg: f32,
}

fn tessellate_bulge_segment(p0: [f32; 2], p1: [f32; 2], bulge: f32) -> Vec<[f32; 2]> {
    let chord = dist_2d(p0, p1);
    if !bulge.is_finite() || bulge.abs() < 1e-6 || chord < 1e-8 {
        return vec![p0, p1];
    }
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let nx = -dy / chord;
    let ny = dx / chord;
    let mx = 0.5 * (p0[0] + p1[0]);
    let my = 0.5 * (p0[1] + p1[1]);
    let s_center = chord * (1.0 - bulge * bulge) / (4.0 * bulge);
    let cx = mx + s_center * nx;
    let cy = my + s_center * ny;
    let r = (p0[0] - cx).hypot(p0[1] - cy);
    if !r.is_finite() || r < 1e-8 {
        return vec![p0, p1];
    }
    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let sweep = 4.0 * bulge.atan();
    let steps = ((sweep.abs() / (std::f32::consts::PI / 18.0)).ceil() as usize).clamp(4, 48);
    let mut pts = Vec::with_capacity(steps + 1);
    pts.push(p0);
    for k in 1..steps {
        let t = k as f32 / steps as f32;
        let ang = a0 + t * sweep;
        pts.push([cx + r * ang.cos(), cy + r * ang.sin()]);
    }
    pts.push(p1);
    pts
}

fn eval_bspline_pt(degree: usize, knots: &[f32], ctrl: &[[f32; 2]], t: f32) -> [f32; 2] {
    let n = ctrl.len();
    if n == 0 {
        return [0.0, 0.0];
    }
    if n == 1 || degree == 0 {
        return ctrl[0];
    }
    let p = degree.min(n - 1);
    if knots.len() < n + p + 1 {
        let idx = ((t.clamp(0.0, 1.0) * (n - 1) as f32).round() as usize).min(n - 1);
        return ctrl[idx];
    }
    let t_min = knots[p];
    let t_max = knots[n];
    let tc = t.clamp(t_min, t_max);
    let mut k = p;
    if (tc - t_max).abs() <= 1e-7 {
        k = n - 1;
    } else {
        for i in p..n {
            if tc >= knots[i] && tc < knots[i + 1] {
                k = i;
                break;
            }
        }
    }
    let mut d: Vec<[f32; 2]> = (0..=p).map(|j| ctrl[k + j - p]).collect();
    for r in 1..=p {
        for j in (r..=p).rev() {
            let i = k + j - p;
            let denom = knots[i + p + 1 - r] - knots[i];
            let alpha = if denom.abs() > 1e-9 {
                (tc - knots[i]) / denom
            } else {
                0.0
            };
            d[j] = [
                (1.0 - alpha) * d[j - 1][0] + alpha * d[j][0],
                (1.0 - alpha) * d[j - 1][1] + alpha * d[j][1],
            ];
        }
    }
    d[p]
}

fn tessellate_bspline_curve(
    degree: usize,
    knots: &[f32],
    ctrl: &[[f32; 2]],
    samples: usize,
) -> Vec<[f32; 2]> {
    let n = ctrl.len();
    if n < 2 {
        return ctrl.to_vec();
    }
    let p = degree.min(n - 1);
    let owned_knots: Vec<f32> = if knots.len() > n + p {
        knots.to_vec()
    } else {
        let m = n + p + 1;
        let interior = m.saturating_sub(2 * (p + 1));
        let mut kv = Vec::with_capacity(m);
        kv.extend(std::iter::repeat_n(0.0_f32, p + 1));
        for i in 1..=interior {
            kv.push(i as f32 / (interior + 1) as f32);
        }
        kv.extend(std::iter::repeat_n(1.0_f32, p + 1));
        kv
    };
    let t0 = owned_knots[p];
    let t1 = owned_knots[n];
    let steps = samples.max(12);
    let mut out = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let t = t0 + (t1 - t0) * (k as f32 / steps as f32);
        out.push(eval_bspline_pt(p, &owned_knots, ctrl, t));
    }
    out
}

fn parse_dxf_pairs(dxf_text: &str) -> Vec<(i32, String)> {
    let lines: Vec<&str> = dxf_text.lines().collect();
    let mut pairs = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        let code_str = lines[i].trim();
        let val = lines[i + 1].trim().to_string();
        if let Ok(code) = code_str.parse::<i32>() {
            pairs.push((code, val));
            i += 2;
        } else {
            i += 1;
        }
    }
    pairs
}

fn expand_bulge_polyline(verts: &[([f32; 2], f32)], closed: bool) -> Vec<[f32; 2]> {
    let n = verts.len();
    if n < 2 {
        return verts.iter().map(|v| v.0).collect();
    }
    let seg_count = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..seg_count {
        let (p0, b) = verts[i];
        let (p1, _) = verts[(i + 1) % n];
        let seg = tessellate_bulge_segment(p0, p1, b);
        if out.is_empty() {
            out.extend_from_slice(&seg);
        } else {
            out.extend_from_slice(&seg[1..]);
        }
    }
    if closed && out.len() > 2 && dist_2d(out[0], *out.last().unwrap()) < 1e-6 {
        out.pop();
    }
    out
}

fn parse_entity_stream(
    pairs: &[(i32, String)],
    start: usize,
    end: usize,
) -> (Vec<RawDxfStroke>, Vec<RawDxfText>, Vec<RawDxfInsert>) {
    let mut strokes = Vec::new();
    let mut texts = Vec::new();
    let mut inserts = Vec::new();

    let mut i = start;
    while i < end {
        if pairs[i].0 != 0 {
            i += 1;
            continue;
        }
        let kind = pairs[i].1.to_uppercase();
        i += 1;
        let ent_start = i;
        while i < end && pairs[i].0 != 0 {
            i += 1;
        }
        let ent = &pairs[ent_start..i];

        match kind.as_str() {
            "LINE" => {
                let mut layer = "0".to_string();
                let mut x1 = 0.0_f32;
                let mut y1 = 0.0_f32;
                let mut x2 = 0.0_f32;
                let mut y2 = 0.0_f32;
                let mut has_10 = false;
                let mut has_11 = false;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        10 => {
                            x1 = v.parse().unwrap_or(0.0);
                            has_10 = true;
                        }
                        20 => y1 = v.parse().unwrap_or(0.0),
                        11 => {
                            x2 = v.parse().unwrap_or(0.0);
                            has_11 = true;
                        }
                        21 => y2 = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                if has_10 && has_11 {
                    strokes.push(RawDxfStroke {
                        layer,
                        points: vec![[x1, y1], [x2, y2]],
                        closed: false,
                    });
                }
            }
            "LWPOLYLINE" => {
                let mut layer = "0".to_string();
                let mut closed = false;
                let mut verts: Vec<([f32; 2], f32)> = Vec::new();
                let mut cur_x: Option<f32> = None;
                let mut cur_y: Option<f32> = None;
                let mut cur_b: f32 = 0.0;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        70 => {
                            let flags: i32 = v.parse().unwrap_or(0);
                            closed = (flags & 1) != 0;
                        }
                        10 => {
                            if let (Some(x), Some(y)) = (cur_x.take(), cur_y.take()) {
                                verts.push(([x, y], cur_b));
                                cur_b = 0.0;
                            }
                            cur_x = v.parse().ok();
                        }
                        20 => cur_y = v.parse().ok(),
                        42 => cur_b = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                if let (Some(x), Some(y)) = (cur_x, cur_y) {
                    verts.push(([x, y], cur_b));
                }
                if verts.len() >= 2 {
                    let pts = expand_bulge_polyline(&verts, closed);
                    strokes.push(RawDxfStroke {
                        layer,
                        points: pts,
                        closed,
                    });
                }
            }
            "POLYLINE" => {
                let mut layer = "0".to_string();
                let mut closed = false;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        70 => {
                            let flags: i32 = v.parse().unwrap_or(0);
                            closed = (flags & 1) != 0;
                        }
                        _ => {}
                    }
                }
                let mut verts: Vec<([f32; 2], f32)> = Vec::new();
                while i < end {
                    if pairs[i].0 == 0 {
                        let sub = pairs[i].1.to_uppercase();
                        i += 1;
                        let s_start = i;
                        while i < end && pairs[i].0 != 0 {
                            i += 1;
                        }
                        if sub == "SEQEND" {
                            break;
                        }
                        if sub == "VERTEX" {
                            let mut vx = 0.0_f32;
                            let mut vy = 0.0_f32;
                            let mut vb = 0.0_f32;
                            for (c, v) in &pairs[s_start..i] {
                                match *c {
                                    10 => vx = v.parse().unwrap_or(0.0),
                                    20 => vy = v.parse().unwrap_or(0.0),
                                    42 => vb = v.parse().unwrap_or(0.0),
                                    _ => {}
                                }
                            }
                            verts.push(([vx, vy], vb));
                        } else {
                            // Unterminated POLYLINE; rewind before unknown entity
                            i = s_start - 1;
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
                if verts.len() >= 2 {
                    let pts = expand_bulge_polyline(&verts, closed);
                    strokes.push(RawDxfStroke {
                        layer,
                        points: pts,
                        closed,
                    });
                }
            }
            "ARC" => {
                let mut layer = "0".to_string();
                let mut cx = 0.0_f32;
                let mut cy = 0.0_f32;
                let mut r = 0.0_f32;
                let mut a0_deg = 0.0_f32;
                let mut a1_deg = 0.0_f32;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        10 => cx = v.parse().unwrap_or(0.0),
                        20 => cy = v.parse().unwrap_or(0.0),
                        40 => r = v.parse().unwrap_or(0.0),
                        50 => a0_deg = v.parse().unwrap_or(0.0),
                        51 => a1_deg = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                if r > 1e-8 {
                    let mut sweep = a1_deg - a0_deg;
                    while sweep <= 0.0 {
                        sweep += 360.0;
                    }
                    let steps = ((sweep / 10.0).ceil() as usize).clamp(4, 64);
                    let mut pts = Vec::with_capacity(steps + 1);
                    for k in 0..=steps {
                        let ang = (a0_deg + sweep * (k as f32 / steps as f32)).to_radians();
                        pts.push([cx + r * ang.cos(), cy + r * ang.sin()]);
                    }
                    strokes.push(RawDxfStroke {
                        layer,
                        points: pts,
                        closed: false,
                    });
                }
            }
            "CIRCLE" => {
                let mut layer = "0".to_string();
                let mut cx = 0.0_f32;
                let mut cy = 0.0_f32;
                let mut r = 0.0_f32;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        10 => cx = v.parse().unwrap_or(0.0),
                        20 => cy = v.parse().unwrap_or(0.0),
                        40 => r = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                if r > 1e-8 {
                    let steps = 32usize;
                    let mut pts = Vec::with_capacity(steps);
                    for k in 0..steps {
                        let ang = 2.0 * std::f32::consts::PI * (k as f32 / steps as f32);
                        pts.push([cx + r * ang.cos(), cy + r * ang.sin()]);
                    }
                    strokes.push(RawDxfStroke {
                        layer,
                        points: pts,
                        closed: true,
                    });
                }
            }
            "SPLINE" => {
                let mut layer = "0".to_string();
                let mut degree: usize = 3;
                let mut closed = false;
                let mut knots = Vec::new();
                let mut ctrl_pts: Vec<[f32; 2]> = Vec::new();
                let mut fit_pts: Vec<[f32; 2]> = Vec::new();
                let mut cx: Option<f32> = None;
                let mut fx: Option<f32> = None;
                for (c, v) in ent {
                    match *c {
                        8 => layer = v.clone(),
                        70 => {
                            let flags: i32 = v.parse().unwrap_or(0);
                            closed = (flags & 1) != 0;
                        }
                        71 => degree = v.parse().unwrap_or(3),
                        40 => {
                            if let Ok(k) = v.parse::<f32>() {
                                knots.push(k);
                            }
                        }
                        10 => cx = v.parse().ok(),
                        20 => {
                            if let (Some(x), Ok(y)) = (cx.take(), v.parse::<f32>()) {
                                ctrl_pts.push([x, y]);
                            }
                        }
                        11 => fx = v.parse().ok(),
                        21 => {
                            if let (Some(x), Ok(y)) = (fx.take(), v.parse::<f32>()) {
                                fit_pts.push([x, y]);
                            }
                        }
                        _ => {}
                    }
                }
                let sampled = if ctrl_pts.len() >= 2 {
                    let samples = (ctrl_pts.len() * 6).clamp(12, 96);
                    tessellate_bspline_curve(degree, &knots, &ctrl_pts, samples)
                } else {
                    fit_pts
                };
                if sampled.len() >= 2 {
                    strokes.push(RawDxfStroke {
                        layer,
                        points: sampled,
                        closed,
                    });
                }
            }
            "TEXT" | "MTEXT" => {
                let mut x = 0.0_f32;
                let mut y = 0.0_f32;
                let mut label = String::new();
                for (c, v) in ent {
                    match *c {
                        10 => x = v.parse().unwrap_or(0.0),
                        20 => y = v.parse().unwrap_or(0.0),
                        1 => label = v.clone(),
                        _ => {}
                    }
                }
                if !label.trim().is_empty() {
                    texts.push(RawDxfText {
                        pos: [x, y],
                        text: label,
                    });
                }
            }
            "INSERT" => {
                let mut ins = RawDxfInsert {
                    block_name: String::new(),
                    x: 0.0,
                    y: 0.0,
                    sx: 1.0,
                    sy: 1.0,
                    rot_deg: 0.0,
                };
                for (c, v) in ent {
                    match *c {
                        2 => ins.block_name = v.clone(),
                        10 => ins.x = v.parse().unwrap_or(0.0),
                        20 => ins.y = v.parse().unwrap_or(0.0),
                        41 => ins.sx = v.parse().unwrap_or(1.0),
                        42 => ins.sy = v.parse().unwrap_or(1.0),
                        50 => ins.rot_deg = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                if !ins.block_name.is_empty() {
                    inserts.push(ins);
                }
            }
            _ => {}
        }
    }

    (strokes, texts, inserts)
}

fn transform_pt(p: [f32; 2], ins: &RawDxfInsert) -> [f32; 2] {
    let sx = p[0] * ins.sx;
    let sy = p[1] * ins.sy;
    let rad = ins.rot_deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    [ins.x + sx * c - sy * s, ins.y + sx * s + sy * c]
}

fn unit_scale_from_name(name: &str) -> Result<(String, f32), String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => Ok(("m".into(), 1.0)),
        "cm" | "centimeter" | "centimeters" => Ok(("cm".into(), 0.01)),
        "mm" | "millimeter" | "millimeters" => Ok(("mm".into(), 0.001)),
        "in" | "inch" | "inches" => Ok(("inch".into(), 0.0254)),
        other => Err(format!(
            "unsupported unit_override '{other}' (expected m, cm, mm, or inch)"
        )),
    }
}

fn infer_dxf_unit(
    strokes: &[RawDxfStroke],
    insunits: Option<i32>,
    measurement: Option<i32>,
    unit_override: Option<&str>,
) -> Result<(String, f32), String> {
    if let Some(ov) = unit_override {
        return unit_scale_from_name(ov);
    }

    // Compute characteristic span of strokes/loops in raw DXF coordinates
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut closed_spans: Vec<f32> = Vec::new();
    for st in strokes {
        let mut s_min_x = f32::INFINITY;
        let mut s_max_x = f32::NEG_INFINITY;
        let mut s_min_y = f32::INFINITY;
        let mut s_max_y = f32::NEG_INFINITY;
        for &p in &st.points {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
            s_min_x = s_min_x.min(p[0]);
            s_max_x = s_max_x.max(p[0]);
            s_min_y = s_min_y.min(p[1]);
            s_max_y = s_max_y.max(p[1]);
        }
        if st.closed && st.points.len() >= 3 {
            let span = (s_max_x - s_min_x).max(s_max_y - s_min_y);
            if span > 1e-6 {
                closed_spans.push(span);
            }
        }
    }

    let ref_span = if !closed_spans.is_empty() {
        closed_spans.sort_by(|a, b| a.total_cmp(b));
        closed_spans[closed_spans.len() / 2]
    } else if min_x.is_finite() {
        (max_x - min_x).max(max_y - min_y)
    } else {
        1.0
    };

    // Trust explicit $INSUNITS when present and physically plausible
    if let Some(code) = insunits {
        let candidate = match code {
            1 => Some(("inch", 0.0254_f32)),
            4 => Some(("mm", 0.001_f32)),
            5 => Some(("cm", 0.01_f32)),
            6 => Some(("m", 1.0_f32)),
            _ => None,
        };
        if let Some((u, s)) = candidate {
            let scaled = ref_span * s;
            if (0.02..=6.0).contains(&scaled) {
                return Ok((u.into(), s));
            }
        }
    }

    // Heuristic inference from standard garment piece dimensions (~0.15 m – 1.30 m)
    if ref_span >= 140.0 {
        Ok(("mm".into(), 0.001))
    } else if ref_span >= 32.0 {
        if measurement == Some(0) && ref_span <= 65.0 {
            Ok(("inch".into(), 0.0254))
        } else {
            Ok(("cm".into(), 0.01))
        }
    } else if ref_span >= 4.0 {
        // 4..32 units -> typical 8"–28" garment piece in inches (0.20 m – 0.71 m)
        if measurement == Some(1) && ref_span >= 15.0 {
            Ok(("cm".into(), 0.01))
        } else {
            Ok(("inch".into(), 0.0254))
        }
    } else {
        Ok(("m".into(), 1.0))
    }
}

/// Stitch open loose strokes (`LINE`, `ARC`, `SPLINE`, open `LWPOLYLINE`) into closed loops
/// within `gap_tol_m`, returning `(closed_loops, stitched_gap_count)`.
fn chain_open_strokes_into_loops(
    open_strokes: &[Vec<[f32; 2]>],
    gap_tol_m: f32,
) -> (Vec<Vec<[f32; 2]>>, usize) {
    let mut used = vec![false; open_strokes.len()];
    let mut loops = Vec::new();
    let mut closed_gaps = 0usize;
    let exact_eps = 1e-5_f32;

    for seed in 0..open_strokes.len() {
        if used[seed] || open_strokes[seed].len() < 2 {
            continue;
        }
        used[seed] = true;
        let mut chain = open_strokes[seed].clone();

        loop {
            // Check if chain already closes back onto its head
            if chain.len() >= 3 {
                let d_close = dist_2d(chain[0], *chain.last().unwrap());
                if d_close <= gap_tol_m {
                    if d_close > exact_eps {
                        closed_gaps += 1;
                    }
                    chain.pop();
                    loops.push(chain);
                    chain = Vec::new();
                    break;
                }
            }

            let tail = *chain.last().unwrap();
            let head = chain[0];
            let mut best: Option<(usize, bool, bool, f32)> = None;
            // (stroke_idx, append_to_tail, reverse_stroke, dist)
            for (idx, st) in open_strokes.iter().enumerate() {
                if used[idx] || st.len() < 2 {
                    continue;
                }
                let s_start = st[0];
                let s_end = *st.last().unwrap();
                let candidates = [
                    (true, false, dist_2d(tail, s_start)),
                    (true, true, dist_2d(tail, s_end)),
                    (false, true, dist_2d(head, s_start)),
                    (false, false, dist_2d(head, s_end)),
                ];
                for (to_tail, rev, d) in candidates {
                    if d <= gap_tol_m && best.is_none_or(|b| d < b.3) {
                        best = Some((idx, to_tail, rev, d));
                    }
                }
            }

            let Some((idx, to_tail, rev, d)) = best else {
                break;
            };
            used[idx] = true;
            if d > exact_eps {
                closed_gaps += 1;
            }
            let mut seg = open_strokes[idx].clone();
            if rev {
                seg.reverse();
            }
            if to_tail {
                chain.extend_from_slice(&seg[1..]);
            } else {
                let mut merged = Vec::with_capacity(seg.len() + chain.len() - 1);
                merged.extend_from_slice(&seg[..seg.len() - 1]);
                merged.extend_from_slice(&chain);
                chain = merged;
            }
        }

        // If chain is almost closed (within 2.5 * gap_tol_m) and has >= 3 vertices, snap-close it
        if chain.len() >= 3 {
            let d_close = dist_2d(chain[0], *chain.last().unwrap());
            if d_close <= (gap_tol_m * 2.5).max(0.005) {
                if d_close > exact_eps {
                    closed_gaps += 1;
                }
                if d_close <= gap_tol_m {
                    chain.pop();
                }
                loops.push(chain);
            }
        }
    }

    (loops, closed_gaps)
}

fn sanitize_panel_id(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        format!("healed_panel_{fallback_idx}")
    } else {
        trimmed
    }
}

/// Automatically assign semantic named edges (`top`/`bottom`/`left`/`right` for 4-sided panels,
/// or `edge_0`, `edge_1`, ... for general N-sided panels) covering the full closed loop.
pub fn auto_assign_named_edges(outer_loop: &[[f32; 2]]) -> Vec<NamedEdge> {
    let n = outer_loop.len();
    if n < 3 {
        return Vec::new();
    }

    // Identify corner vertices (turning angle >= 28 deg)
    let mut corners = Vec::new();
    for i in 0..n {
        let prev = outer_loop[(i + n - 1) % n];
        let curr = outer_loop[i];
        let next = outer_loop[(i + 1) % n];
        let v1x = curr[0] - prev[0];
        let v1y = curr[1] - prev[1];
        let v2x = next[0] - curr[0];
        let v2y = next[1] - curr[1];
        let l1 = v1x.hypot(v1y);
        let l2 = v2x.hypot(v2y);
        if l1 > 1e-8 && l2 > 1e-8 {
            let cos_turn = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
            if cos_turn < 28.0_f32.to_radians().cos() {
                corners.push(i);
            }
        }
    }

    // If fewer than 3 sharp corners (e.g., smooth circle/oval), split at 4 cardinal extrema
    if corners.len() < 3 {
        if n <= 8 {
            corners = (0..n).collect();
        } else {
            let q = n / 4;
            corners = vec![0, q, 2 * q, 3 * q];
        }
    }

    // Build contiguous vertex index chains between consecutive corners
    let m = corners.len();
    let mut chains: Vec<Vec<usize>> = Vec::with_capacity(m);
    for k in 0..m {
        let start = corners[k];
        let end = corners[(k + 1) % m];
        let mut chain = vec![start];
        let mut cur = start;
        while cur != end {
            cur = (cur + 1) % n;
            chain.push(cur);
        }
        chains.push(chain);
    }

    // For 4-sided panels, assign unique geometric semantic names: bottom, right, top, left
    if chains.len() == 4 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &p in outer_loop {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let half_w = (0.5 * (max_x - min_x)).max(1e-6);
        let half_h = (0.5 * (max_y - min_y)).max(1e-6);

        // Compute normalized midpoint direction for each chain
        let mut scores: Vec<(usize, [f32; 4])> = Vec::with_capacity(4);
        for (idx, ch) in chains.iter().enumerate() {
            let mut mx = 0.0_f32;
            let mut my = 0.0_f32;
            for &vi in ch {
                mx += outer_loop[vi][0];
                my += outer_loop[vi][1];
            }
            mx /= ch.len() as f32;
            my /= ch.len() as f32;
            let nx = (mx - cx) / half_w;
            let ny = (my - cy) / half_h;
            // Scores for [top, bottom, left, right]
            scores.push((idx, [ny, -ny, -nx, nx]));
        }

        // Exact 4x4 best assignment over the 24 permutations of [top, bottom, left, right]
        let names = ["top", "bottom", "left", "right"];
        let perms: [[usize; 4]; 24] = [
            [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
            [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
            [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
            [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
        ];
        let mut best_perm = perms[0];
        let mut best_score = f32::NEG_INFINITY;
        for perm in perms {
            let sc = scores[0].1[perm[0]]
                + scores[1].1[perm[1]]
                + scores[2].1[perm[2]]
                + scores[3].1[perm[3]];
            if sc > best_score {
                best_score = sc;
                best_perm = perm;
            }
        }
        return chains
            .into_iter()
            .enumerate()
            .map(|(i, vertex_indices)| NamedEdge {
                name: names[best_perm[i]].to_string(),
                vertex_indices,
            })
            .collect();
    }

    chains
        .into_iter()
        .enumerate()
        .map(|(i, vertex_indices)| NamedEdge {
            name: format!("edge_{i}"),
            vertex_indices,
        })
        .collect()
}

/// Import a dirty, real-world DXF with arbitrary layer names, loose `LINE`/`ARC`/`SPLINE`
/// segments, open gaps, duplicate vertices, micro-edges, arbitrary units, CW winding,
/// bowties, and concentric Cut/Sew loops into clean `PanelSpecV2` objects + [`RawHealReport`].
pub fn import_dirty_dxf_with_heal(
    dxf_text: &str,
    unit_override: Option<&str>,
    rdp_eps_mm: f32,
) -> Result<(Vec<PanelSpecV2>, RawHealReport), String> {
    let pairs = parse_dxf_pairs(dxf_text);
    if pairs.is_empty() {
        return Err("empty or unreadable DXF content".into());
    }

    let mut report = RawHealReport {
        source_format: "dxf_dirty".into(),
        ..Default::default()
    };

    // 1. Scan HEADER ($INSUNITS, $MEASUREMENT), BLOCKS, and ENTITIES sections
    let mut insunits: Option<i32> = None;
    let mut measurement: Option<i32> = None;
    let mut blocks: HashMap<String, RawDxfBlock> = HashMap::new();
    let mut entity_strokes: Vec<RawDxfStroke> = Vec::new();
    let mut entity_texts: Vec<RawDxfText> = Vec::new();
    let mut entity_inserts: Vec<RawDxfInsert> = Vec::new();

    let mut idx = 0;
    let n_pairs = pairs.len();
    let mut saw_sections = false;

    while idx < n_pairs {
        if pairs[idx].0 == 0 && pairs[idx].1.eq_ignore_ascii_case("SECTION") {
            saw_sections = true;
            idx += 1;
            let sec_name = if idx < n_pairs && pairs[idx].0 == 2 {
                let s = pairs[idx].1.to_uppercase();
                idx += 1;
                s
            } else {
                String::new()
            };
            let sec_start = idx;
            while idx < n_pairs
                && !(pairs[idx].0 == 0 && pairs[idx].1.eq_ignore_ascii_case("ENDSEC"))
            {
                idx += 1;
            }
            let sec_end = idx;

            match sec_name.as_str() {
                "HEADER" => {
                    let mut j = sec_start;
                    while j + 1 < sec_end {
                        if pairs[j].0 == 9
                            && pairs[j].1.eq_ignore_ascii_case("$INSUNITS")
                            && let Ok(v) = pairs[j + 1].1.parse::<i32>()
                        {
                            insunits = Some(v);
                        } else if pairs[j].0 == 9
                            && pairs[j].1.eq_ignore_ascii_case("$MEASUREMENT")
                            && let Ok(v) = pairs[j + 1].1.parse::<i32>()
                        {
                            measurement = Some(v);
                        }
                        j += 1;
                    }
                }
                "BLOCKS" => {
                    let mut j = sec_start;
                    while j < sec_end {
                        if pairs[j].0 == 0 && pairs[j].1.eq_ignore_ascii_case("BLOCK") {
                            j += 1;
                            let mut blk_name = String::new();
                            while j < sec_end && pairs[j].0 != 0 {
                                if pairs[j].0 == 2 {
                                    blk_name = pairs[j].1.clone();
                                }
                                j += 1;
                            }
                            let body_start = j;
                            while j < sec_end
                                && !(pairs[j].0 == 0 && pairs[j].1.eq_ignore_ascii_case("ENDBLK"))
                            {
                                j += 1;
                            }
                            let body_end = j;
                            if !blk_name.is_empty() && !blk_name.starts_with('*') {
                                let (st, tx, _) = parse_entity_stream(&pairs, body_start, body_end);
                                blocks.insert(
                                    blk_name,
                                    RawDxfBlock {
                                        strokes: st,
                                        texts: tx,
                                    },
                                );
                            }
                        }
                        j += 1;
                    }
                }
                "ENTITIES" => {
                    let (st, tx, ins) = parse_entity_stream(&pairs, sec_start, sec_end);
                    entity_strokes.extend(st);
                    entity_texts.extend(tx);
                    entity_inserts.extend(ins);
                }
                _ => {}
            }
        }
        idx += 1;
    }

    // Support minimal/sectionless dirty DXF snippets containing raw entities directly
    if !saw_sections {
        let (st, tx, ins) = parse_entity_stream(&pairs, 0, n_pairs);
        entity_strokes.extend(st);
        entity_texts.extend(tx);
        entity_inserts.extend(ins);
    }

    // Instantiate INSERT references into strokes/texts
    let mut all_strokes = entity_strokes;
    let mut all_texts = entity_texts;
    for ins in &entity_inserts {
        if let Some(blk) = blocks.get(&ins.block_name) {
            for st in &blk.strokes {
                all_strokes.push(RawDxfStroke {
                    layer: st.layer.clone(),
                    points: st.points.iter().map(|&p| transform_pt(p, ins)).collect(),
                    closed: st.closed,
                });
            }
            for tx in &blk.texts {
                all_texts.push(RawDxfText {
                    pos: transform_pt(tx.pos, ins),
                    text: tx.text.clone(),
                });
            }
        }
    }
    if all_strokes.is_empty() && !blocks.is_empty() {
        for blk in blocks.values() {
            all_strokes.extend(blk.strokes.clone());
            all_texts.extend(blk.texts.clone());
        }
    }

    if all_strokes.is_empty() {
        return Err("no geometric entities (LINE/LWPOLYLINE/POLYLINE/ARC/CIRCLE/SPLINE) found in DXF".into());
    }

    // 2. Unit auto-inference
    let (inferred_unit, scale_to_m) =
        infer_dxf_unit(&all_strokes, insunits, measurement, unit_override)?;
    report.inferred_unit = inferred_unit;
    report.scale_to_m = scale_to_m;

    // Scale all strokes and texts into meters
    for st in &mut all_strokes {
        for p in &mut st.points {
            p[0] *= scale_to_m;
            p[1] *= scale_to_m;
        }
    }
    for tx in &mut all_texts {
        tx.pos[0] *= scale_to_m;
        tx.pos[1] *= scale_to_m;
    }

    // 3. Separate already-closed loops from loose open segments and stitch open segments
    let gap_tol_m = 0.002_f32;
    let micro_edge_m = 0.0005_f32;
    let rdp_eps_m = rdp_eps_mm.max(0.0) * 0.001;

    let mut candidate_loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut open_by_layer: HashMap<String, Vec<Vec<[f32; 2]>>> = HashMap::new();
    let mut layer_order: Vec<String> = Vec::new();

    for st in all_strokes {
        if st.points.len() < 2 {
            continue;
        }
        let d_end = dist_2d(st.points[0], *st.points.last().unwrap());
        if st.closed || (st.points.len() >= 3 && d_end <= gap_tol_m) {
            candidate_loops.push(st.points);
        } else {
            if !open_by_layer.contains_key(&st.layer) {
                layer_order.push(st.layer.clone());
            }
            open_by_layer.entry(st.layer).or_default().push(st.points);
        }
    }

    // First stitch per-layer (preserves clean separation of Cut vs Sew layers when on distinct layers),
    // then stitch any leftover unclosed open strokes across layers as fallback.
    let mut leftover_open: Vec<Vec<[f32; 2]>> = Vec::new();
    for layer in layer_order {
        if let Some(strokes) = open_by_layer.remove(&layer) {
            let (stitched, gaps) = chain_open_strokes_into_loops(&strokes, gap_tol_m);
            if stitched.is_empty() {
                leftover_open.extend(strokes);
            } else {
                report.closed_gaps += gaps;
                candidate_loops.extend(stitched);
            }
        }
    }
    if !leftover_open.is_empty() {
        let (stitched, gaps) = chain_open_strokes_into_loops(&leftover_open, gap_tol_m);
        report.closed_gaps += gaps;
        candidate_loops.extend(stitched);
    }

    if candidate_loops.is_empty() {
        return Err("no closed loops could be formed from DXF entities".into());
    }

    // 4. Heal every candidate loop
    let mut healed_loops: Vec<(Vec<[f32; 2]>, f64)> = Vec::new();
    for raw_loop in candidate_loops {
        match heal_raw_polygon(&raw_loop, gap_tol_m, micro_edge_m, rdp_eps_m) {
            Ok((clean, st)) => {
                report.dedup_vertices += st.dedup_vertices;
                report.closed_gaps += st.closed_gaps;
                report.removed_micro_edges += st.removed_micro_edges;
                if st.fixed_winding {
                    report.fixed_winding_count += 1;
                }
                report.clipped_bowties += st.clipped_bowties;
                report.simplified_vertices += st.simplified_vertices;
                let area = signed_area_2d(&clean).abs();
                if area >= 1e-4 {
                    healed_loops.push((clean, area));
                } else {
                    report.warnings.push(format!(
                        "discarded tiny debris loop (area {:.6} m^2)",
                        area
                    ));
                }
            }
            Err(e) => {
                report.warnings.push(format!("skipped invalid loop: {e}"));
            }
        }
    }

    if healed_loops.is_empty() {
        return Err("all DXF loops were degenerate after healing".into());
    }

    // 5. Sort by descending area and separate concentric outer-Cut vs inner-Sew loops (and interior holes)
    healed_loops.sort_by(|a, b| b.1.total_cmp(&a.1));

    let m = healed_loops.len();
    let mut consumed = vec![false; m];
    let mut panels: Vec<PanelSpecV2> = Vec::new();
    let mut used_ids: HashSet<String> = HashSet::new();

    for i in 0..m {
        if consumed[i] {
            continue;
        }
        consumed[i] = true;
        let outer_candidate = &healed_loops[i].0;
        let outer_area = healed_loops[i].1;

        let mut sew_loop: Option<Vec<[f32; 2]>> = None;
        let mut cut_loop: Option<Vec<[f32; 2]>> = None;
        let mut inferred_sa_mm = 0.0_f32;
        let mut holes: Vec<Vec<[f32; 2]>> = Vec::new();

        for j in (i + 1)..m {
            if consumed[j] {
                continue;
            }
            let inner = &healed_loops[j].0;
            let inner_area = healed_loops[j].1;
            let inside_count = inner
                .iter()
                .filter(|&&p| point_in_poly_2d(p, outer_candidate))
                .count();
            if inside_count * 4 < inner.len() * 3 {
                continue;
            }

            // Compute boundary offset distances from inner vertices to outer boundary
            let dists: Vec<f32> = inner
                .iter()
                .map(|&p| point_to_polygon_boundary_dist(p, outer_candidate))
                .collect();
            let mean_d = dists.iter().sum::<f32>() / dists.len().max(1) as f32;
            let max_d = dists.iter().copied().fold(0.0_f32, f32::max);
            let area_ratio = inner_area / outer_area.max(1e-12);

            if sew_loop.is_none()
                && area_ratio >= 0.45
                && (0.002..=0.045).contains(&mean_d)
                && max_d <= 0.07
            {
                // Concentric Cut (outer) + Sew (inner) pair!
                sew_loop = Some(inner.clone());
                cut_loop = Some(outer_candidate.clone());
                inferred_sa_mm = (mean_d * 1000.0 * 10.0).round() * 0.1;
                consumed[j] = true;
                report.separated_cut_sew_count += 1;
            } else if area_ratio < 0.45 {
                let mut hole_cw = inner.clone();
                if signed_area_2d(&hole_cw) > 0.0 {
                    hole_cw.reverse();
                }
                holes.push(hole_cw);
                consumed[j] = true;
            }
        }

        let final_sew = sew_loop.unwrap_or_else(|| outer_candidate.clone());
        let named_edges = auto_assign_named_edges(&final_sew);

        // Find optional TEXT label inside this panel
        let mut base_id = format!("healed_panel_{}", panels.len());
        for tx in &all_texts {
            if point_in_poly_2d(tx.pos, &final_sew) {
                base_id = sanitize_panel_id(&tx.text, panels.len());
                break;
            }
        }
        let mut final_id = base_id.clone();
        let mut suffix = 1usize;
        while used_ids.contains(&final_id) {
            final_id = format!("{base_id}_{suffix}");
            suffix += 1;
        }
        used_ids.insert(final_id.clone());

        panels.push(PanelSpecV2 {
            id: final_id,
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 15.0,
            mesh_mode: MeshMode::Tri,
            outer_loop: final_sew,
            named_edges,
            holes,
            internal_lines: Vec::new(),
            zones: Vec::new(),
            local_refinements: Vec::new(),
            arrange: Some(ArrangeSpecV2::BvWrap {
                group: BvGroup::Torso,
                h_norm: 0.5,
                theta_deg: 0.0,
                offset_mm: 10.0,
                curvature_ratio: 0.5,
            }),
            anchors: Vec::new(),
            curve_edges: Vec::new(),
            seam_allowance_default_mm: inferred_sa_mm,
            cut_loop: cut_loop.unwrap_or_default(),
            notches: Vec::new(),
            symmetry_group: None,
            grading_rules: Vec::new(),
            ..Default::default()
        });
    }

    report.panel_count = panels.len();
    Ok((panels, report))
}

// ============================================================================
// Layer Clone (MD Layer Clone Under / Over)
// ============================================================================

/// Clone a 2D pattern panel directly Under (`layer - 1`) or Over (`layer + 1`) the source panel
/// (Marvelous Designer Layer Clone Under/Over for linings, facings, and padded shells).
pub fn layer_clone_panel(
    panel: &PanelSpecV2,
    offset_direction: &str,
    new_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    let id_trimmed = new_id.trim();
    if id_trimmed.is_empty() || id_trimmed == panel.id {
        return Err(PatternError::InvalidParam {
            param: "new_id".into(),
            reason: "new_id must be non-empty and distinct from source panel id".into(),
        });
    }

    let (layer_delta, mode) = match offset_direction.trim().to_ascii_lowercase().as_str() {
        "under" => (-1_i32, SuperimposeMode::Under),
        "over" => (1_i32, SuperimposeMode::Over),
        other => {
            return Err(PatternError::InvalidParam {
                param: "offset_direction".into(),
                reason: format!("expected 'under' or 'over', got '{other}'"),
            });
        }
    };

    let mut cloned = panel.clone();
    cloned.id = id_trimmed.to_string();
    cloned.layer = panel.layer.saturating_add(layer_delta);
    cloned.arrange = Some(ArrangeSpecV2::LayerClone {
        source_panel: panel.id.clone(),
        mode,
        turned_seam: true,
    });
    cloned.symmetry_group = Some(
        panel
            .symmetry_group
            .clone()
            .unwrap_or_else(|| format!("layer_clone_{}", panel.id)),
    );
    Ok(cloned)
}

// ============================================================================
// Topstitch Geometry (MD Inward Offset + Multi-Row Dash Sampling)
// ============================================================================

/// Generate 2D topstitch dashed polylines inward from a panel boundary edge.
/// Each inner `Vec<[f32; 2]>` represents one stitch dash segment along one of `spec.rows` rows.
pub fn generate_topstitch_polylines(
    panel: &PanelSpecV2,
    spec: &TopstitchSpec,
) -> Result<Vec<Vec<[f32; 2]>>, PatternError> {
    spec.validate().map_err(|e| PatternError::InvalidParam {
        param: "topstitch".into(),
        reason: e.to_string(),
    })?;

    let (_, edge_pts) = extract_named_edge_points(panel, &spec.edge_name)?;
    if edge_pts.len() < 2 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: format!("edge '{}' has fewer than 2 points", spec.edge_name),
        });
    }

    // Determine consistent inward normal sign by probing panel interior at the edge midpoint.
    let (mid_pt, mid_tan) = sample_polyline_at_u(&edge_pts, 0.5)?;
    let left_n = [-mid_tan[1], mid_tan[0]];
    let probe_eps = 1e-3_f32;
    let probe_left = [mid_pt[0] + probe_eps * left_n[0], mid_pt[1] + probe_eps * left_n[1]];
    let probe_right = [mid_pt[0] - probe_eps * left_n[0], mid_pt[1] - probe_eps * left_n[1]];
    let normal_sign = if point_in_poly_2d(probe_left, &panel.outer_loop) {
        1.0_f32
    } else if point_in_poly_2d(probe_right, &panel.outer_loop) {
        -1.0_f32
    } else if signed_area_2d(&panel.outer_loop) >= 0.0 {
        1.0_f32
    } else {
        -1.0_f32
    };

    // Per-segment inward unit normals
    let n_segs = edge_pts.len() - 1;
    let mut seg_normals: Vec<[f32; 2]> = Vec::with_capacity(n_segs);
    for i in 0..n_segs {
        let dx = edge_pts[i + 1][0] - edge_pts[i][0];
        let dy = edge_pts[i + 1][1] - edge_pts[i][1];
        let len = dx.hypot(dy).max(1e-8);
        seg_normals.push([normal_sign * (-dy / len), normal_sign * (dx / len)]);
    }

    let stitch_len_m = (spec.stitch_length_mm * 0.001).max(1e-4);
    let dash_len_m = stitch_len_m * 0.65;
    let mut all_dashes: Vec<Vec<[f32; 2]>> = Vec::new();

    for row in 0..spec.rows {
        let offset_m = (spec.offset_mm + (row as f32) * spec.row_spacing_mm) * 0.001;
        let mut row_poly: Vec<[f32; 2]> = Vec::with_capacity(edge_pts.len());
        for i in 0..edge_pts.len() {
            let n_vec = if i == 0 {
                seg_normals[0]
            } else if i == edge_pts.len() - 1 {
                seg_normals[n_segs - 1]
            } else {
                let n0 = seg_normals[i - 1];
                let n1 = seg_normals[i];
                let bx = n0[0] + n1[0];
                let by = n0[1] + n1[1];
                let bl = bx.hypot(by);
                if bl < 1e-6 {
                    n0
                } else {
                    let ux = bx / bl;
                    let uy = by / bl;
                    let denom = (ux * n0[0] + uy * n0[1]).max(0.4);
                    let miter = (1.0 / denom).min(2.5);
                    [ux * miter, uy * miter]
                }
            };
            row_poly.push([
                edge_pts[i][0] + offset_m * n_vec[0],
                edge_pts[i][1] + offset_m * n_vec[1],
            ]);
        }

        let total_len = polyline_arc_length(&row_poly);
        if total_len < 1e-6 {
            continue;
        }
        if total_len <= stitch_len_m {
            all_dashes.push(row_poly);
            continue;
        }

        let mut s = 0.0_f32;
        while s < total_len - 1e-6 {
            let s_end = (s + dash_len_m).min(total_len);
            let u0 = (s / total_len).clamp(0.0, 1.0);
            let u1 = (s_end / total_len).clamp(0.0, 1.0);
            let (p0, _) = sample_polyline_at_u(&row_poly, u0)?;
            let (p1, _) = sample_polyline_at_u(&row_poly, u1)?;
            if dist2d(p0, p1) > 1e-7 {
                all_dashes.push(vec![p0, p1]);
            }
            s += stitch_len_m;
        }
    }

    Ok(all_dashes)
}

// ============================================================================
// Metric-Preserving 0–1 UV Packing (Skyline / Shelf 2D Bin Packing)
// ============================================================================

#[derive(Debug, Clone)]
struct PanelBox {
    panel_id: String,
    min_x: f32,
    min_y: f32,
    w: f32,
    h: f32,
    poly_area: f32,
}

#[derive(Debug, Clone)]
struct PlacedBox {
    idx: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rotated_90: bool,
}

/// Skyline bottom-left strip packer in metric coordinates with explicit inter-panel gap `gap_m`.
fn pack_skyline_strip(items: &[PanelBox], order: &[usize], strip_w: f32, gap_m: f32) -> Option<(Vec<PlacedBox>, f32, f32)> {
    // Skyline segments: (x_start, width, y_height)
    let mut skyline: Vec<(f32, f32, f32)> = vec![(0.0, strip_w, 0.0)];
    let mut placed: Vec<PlacedBox> = Vec::with_capacity(items.len());
    let mut used_w = 0.0_f32;
    let mut used_h = 0.0_f32;

    for &idx in order {
        let item = &items[idx];
        let orientations = [
            (item.w, item.h, false),
            (item.h, item.w, true),
        ];

        let mut best: Option<(usize, f32, f32, f32, f32, bool)> = None;
        // (seg_idx, x, y, w_eff, h_eff, rot)
        for &(rw, rh, rot) in &orientations {
            let bw = rw + gap_m;
            let bh = rh + gap_m;
            if bw > strip_w + 1e-6 {
                continue;
            }
            for s_i in 0..skyline.len() {
                let x = skyline[s_i].0;
                if x + bw > strip_w + 1e-6 {
                    continue;
                }
                // Compute max skyline y across all segments overlapped by [x, x + bw]
                let mut max_y = skyline[s_i].2;
                let mut rem = bw;
                let mut k = s_i;
                while rem > 1e-6 && k < skyline.len() {
                    max_y = max_y.max(skyline[k].2);
                    rem -= skyline[k].1;
                    k += 1;
                }
                if rem > 1e-5 {
                    continue;
                }
                let top_y = max_y + bh;
                let is_better = match best {
                    None => true,
                    Some((_, bx, by, _, bh_prev, _)) => {
                        let prev_top = by + bh_prev;
                        top_y < prev_top - 1e-6 || ((top_y - prev_top).abs() <= 1e-6 && x < bx)
                    }
                };
                if is_better {
                    best = Some((s_i, x, max_y, bw, bh, rot));
                }
            }
        }

        let (seg_i, px, py, bw, bh, rot) = best?;

        let (rw, rh) = if rot {
            (item.h, item.w)
        } else {
            (item.w, item.h)
        };
        placed.push(PlacedBox {
            idx,
            x: px,
            y: py,
            w: rw,
            h: rh,
            rotated_90: rot,
        });
        used_w = used_w.max(px + rw);
        used_h = used_h.max(py + rh);

        // Update skyline: insert (px, bw, py + bh) and trim/split covered segments
        let new_seg = (px, bw, py + bh);
        let new_end = px + bw;
        let mut next_sky = Vec::with_capacity(skyline.len() + 2);
        for (i, &(sx, sw, sy)) in skyline.iter().enumerate() {
            let s_end = sx + sw;
            if i < seg_i || s_end <= px + 1e-7 || sx >= new_end - 1e-7 {
                next_sky.push((sx, sw, sy));
            } else {
                if sx < px - 1e-7 {
                    next_sky.push((sx, px - sx, sy));
                }
                if s_end > new_end + 1e-7 {
                    next_sky.push((new_end, s_end - new_end, sy));
                }
            }
        }
        next_sky.push(new_seg);
        next_sky.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Merge adjacent segments with identical height
        let mut merged: Vec<(f32, f32, f32)> = Vec::with_capacity(next_sky.len());
        for seg in next_sky {
            if seg.1 <= 1e-7 {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && (last.2 - seg.2).abs() <= 1e-6
                && ((last.0 + last.1) - seg.0).abs() <= 1e-5
            {
                last.1 += seg.1;
                continue;
            }
            merged.push(seg);
        }
        skyline = merged;
    }

    Some((placed, used_w, used_h))
}

/// Pack 2D pattern panels into a single `[0, 1]^2` UV atlas with **uniform metric scale**
/// (preserving every panel's aspect ratio to `< 1e-6`) and **strictly zero overlap**.
pub fn pack_panel_uvs(panels: &[PanelSpecV2], margin: f32) -> Result<UvPackResult, PatternError> {
    if !margin.is_finite() || !(0.0..0.25).contains(&margin) {
        return Err(PatternError::InvalidParam {
            param: "margin".into(),
            reason: "margin must be finite and in [0.0, 0.25)".into(),
        });
    }
    if panels.is_empty() {
        return Ok(UvPackResult {
            panel_uvs: Vec::new(),
            utilization: 0.0,
            atlas_width: 0.0,
            atlas_height: 0.0,
            margin,
        });
    }

    let mut boxes: Vec<PanelBox> = Vec::with_capacity(panels.len());
    let mut sum_area = 0.0_f32;
    let mut max_dim = 0.0_f32;
    let mut sum_w = 0.0_f32;

    for p in panels {
        if p.outer_loop.len() < 3 {
            return Err(PatternError::InvalidGeometry {
                panel: p.id.clone(),
                reason: "panel outer_loop has fewer than 3 vertices".into(),
            });
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &pt in &p.outer_loop {
            min_x = min_x.min(pt[0]);
            max_x = max_x.max(pt[0]);
            min_y = min_y.min(pt[1]);
            max_y = max_y.max(pt[1]);
        }
        let w = (max_x - min_x).max(1e-5);
        let h = (max_y - min_y).max(1e-5);
        let poly_area = signed_area_2d(&p.outer_loop).abs() as f32;
        sum_area += w * h;
        max_dim = max_dim.max(w).max(h);
        sum_w += w.max(h);
        boxes.push(PanelBox {
            panel_id: p.id.clone(),
            min_x,
            min_y,
            w,
            h,
            poly_area,
        });
    }

    // Sort panels tallest/largest-first for high packing density
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = boxes[a].h.max(boxes[a].w);
        let mb = boxes[b].h.max(boxes[b].w);
        mb.total_cmp(&ma)
            .then_with(|| (boxes[b].w * boxes[b].h).total_cmp(&(boxes[a].w * boxes[a].h)))
    });

    // Fixed-point refine metric gap `gap_m = margin * atlas_side` so UV clearance >= margin
    let mut side_est = sum_area.sqrt().max(max_dim);
    let mut best_layout: Option<(Vec<PlacedBox>, f32, f32)> = None;

    for _iter in 0..3 {
        let gap_m = (margin * side_est).max(1e-5 * side_est);
        let min_strip = max_dim + gap_m;
        let max_strip = (sum_w + gap_m * boxes.len() as f32).max(min_strip * 1.1);

        let mut iter_best: Option<(Vec<PlacedBox>, f32, f32)> = None;
        let samples = 24usize;
        for s in 0..=samples {
            let frac = s as f32 / samples as f32;
            let cand_w = min_strip + (max_strip - min_strip) * frac * frac;
            if let Some((pl, uw, uh)) = pack_skyline_strip(&boxes, &order, cand_w, gap_m) {
                let side = uw.max(uh);
                if iter_best
                    .as_ref()
                    .is_none_or(|(_, bw, bh)| side < bw.max(*bh))
                {
                    iter_best = Some((pl, uw, uh));
                }
            }
        }
        if let Some((pl, uw, uh)) = iter_best {
            side_est = uw.max(uh).max(1e-6);
            best_layout = Some((pl, uw, uh));
        }
    }

    let (placed, used_w, used_h) = best_layout.ok_or_else(|| PatternError::InvalidGeometry {
        panel: "atlas".into(),
        reason: "failed to pack panels into UV atlas".into(),
    })?;

    let atlas_side = used_w.max(used_h).max(1e-6);
    let usable = (1.0 - 2.0 * margin).max(0.1);
    let scale = usable / atlas_side;

    // Emit transforms in original panel order
    let mut placed_by_idx: Vec<Option<PlacedBox>> = vec![None; boxes.len()];
    for p in placed {
        let p_idx = p.idx;
        placed_by_idx[p_idx] = Some(p);
    }

    let mut panel_uvs = Vec::with_capacity(boxes.len());
    let mut total_uv_poly_area = 0.0_f32;
    let mut max_u = 0.0_f32;
    let mut max_v = 0.0_f32;

    for (i, b) in boxes.iter().enumerate() {
        let p = placed_by_idx[i].as_ref().unwrap();
        let u0 = margin + p.x * scale;
        let v0 = margin + p.y * scale;
        let u1 = u0 + p.w * scale;
        let v1 = v0 + p.h * scale;
        max_u = max_u.max(u1);
        max_v = max_v.max(v1);
        total_uv_poly_area += b.poly_area * scale * scale;

        let offset = if p.rotated_90 {
            [u0 - b.min_y * scale, v0 - b.min_x * scale]
        } else {
            [u0 - b.min_x * scale, v0 - b.min_y * scale]
        };

        panel_uvs.push(PanelUvTransform {
            panel_id: b.panel_id.clone(),
            offset,
            scale,
            rotated_90: p.rotated_90,
            uv_min: [u0, v0],
            uv_max: [u1, v1],
            source_width_m: b.w,
            source_height_m: b.h,
        });
    }

    let atlas_width = (max_u + margin).min(1.0);
    let atlas_height = (max_v + margin).min(1.0);
    let utilization = (total_uv_poly_area / (atlas_width * atlas_height).max(1e-6)).clamp(0.0, 1.0);

    Ok(UvPackResult {
        panel_uvs,
        utilization,
        atlas_width,
        atlas_height,
        margin,
    })
}

// ============================================================================
// Watertight Double-Sided Thick OBJ Extrusion
// ============================================================================

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Export a watertight double-sided thick Wavefront OBJ shell:
/// - Front surface (`F` triangles, outward normals `+n`)
/// - Back surface offset by `-thickness_m * n` (`F` reversed triangles, outward normals `-n`)
/// - Stitched boundary rim quads split into `2 * B` triangles (`F_rim`) with exact opposite
///   half-edges and consistent outward normals so every edge in the solid is 2-manifold watertight!
pub fn export_thick_obj(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    panel_ids: &[String],
    panel_vertex_offsets: &[usize],
    panel_thickness_mm: &[f32],
    uvs: Option<&[[f32; 2]]>,
) -> String {
    let n = verts.len();
    if n == 0 || tris.is_empty() {
        return "# mrelay_garment_core v0.4.0 Thick OBJ (empty)\n".to_string();
    }

    // 1. Area-weighted per-vertex normals for front sheet
    let mut front_normals = vec![[0.0_f32; 3]; n];
    for &[a, b, c] in tris {
        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
        if ia >= n || ib >= n || ic >= n {
            continue;
        }
        let fnrm = cross3(sub3(verts[ib], verts[ia]), sub3(verts[ic], verts[ia]));
        for &idx in &[ia, ib, ic] {
            front_normals[idx][0] += fnrm[0];
            front_normals[idx][1] += fnrm[1];
            front_normals[idx][2] += fnrm[2];
        }
    }
    for nrm in &mut front_normals {
        *nrm = normalize3(*nrm);
    }

    // 2. Per-vertex panel index & thickness in meters
    let mut vert_panel = vec![0usize; n];
    let mut vert_thick_m = vec![0.001_f32; n];
    if !panel_vertex_offsets.is_empty() {
        for p in 0..panel_vertex_offsets.len() {
            let start = panel_vertex_offsets[p].min(n);
            let end = panel_vertex_offsets
                .get(p + 1)
                .copied()
                .unwrap_or(n)
                .min(n);
            let t_mm = panel_thickness_mm.get(p).copied().unwrap_or(1.0);
            let t_m = if t_mm.is_finite() {
                t_mm.max(0.05) * 0.001
            } else {
                0.001
            };
            for vi in start..end {
                vert_panel[vi] = p;
                vert_thick_m[vi] = t_m;
            }
        }
    } else if let Some(&t0) = panel_thickness_mm.first() {
        let t_m = if t0.is_finite() {
            t0.max(0.05) * 0.001
        } else {
            0.001
        };
        vert_thick_m.fill(t_m);
    }

    // 3. Build combined vertex array: [front 0..n, back n..2n]
    let mut all_verts = Vec::with_capacity(2 * n);
    all_verts.extend_from_slice(verts);
    for i in 0..n {
        let p = verts[i];
        let nrm = front_normals[i];
        let t = vert_thick_m[i];
        all_verts.push([p[0] - t * nrm[0], p[1] - t * nrm[1], p[2] - t * nrm[2]]);
    }

    // 4. Detect boundary directed half-edges `(u, v)` whose opposite `(v, u)` does not exist
    let mut directed_edges: HashMap<(u32, u32), usize> = HashMap::with_capacity(tris.len() * 3);
    let mut edge_list: Vec<(u32, u32)> = Vec::with_capacity(tris.len() * 3);
    for &[a, b, c] in tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *directed_edges.entry((u, v)).or_insert(0) += 1;
            edge_list.push((u, v));
        }
    }
    let mut boundary_edges: Vec<(u32, u32)> = Vec::new();
    for (u, v) in edge_list {
        if !directed_edges.contains_key(&(v, u)) {
            boundary_edges.push((u, v));
        }
    }

    // 5. Assemble watertight triangle list:
    //    - Front: (a, b, c)
    //    - Back:  (n+a, n+c, n+b)
    //    - Rim:   (u, n+u, v) and (v, n+u, n+v) -> exact half-edge twin cancellation & outward normal!
    let n_u32 = n as u32;
    let total_tris = 2 * tris.len() + 2 * boundary_edges.len();
    let mut out_tris: Vec<([u32; 3], usize)> = Vec::with_capacity(total_tris);

    for &[a, b, c] in tris {
        let p_idx = vert_panel[a as usize];
        out_tris.push(([a, b, c], p_idx));
    }
    for &[a, b, c] in tris {
        let p_idx = vert_panel[a as usize];
        out_tris.push(([n_u32 + a, n_u32 + c, n_u32 + b], p_idx));
    }
    for &(u, v) in &boundary_edges {
        let p_idx = vert_panel[u as usize];
        out_tris.push(([u, n_u32 + u, v], p_idx));
        out_tris.push(([v, n_u32 + u, n_u32 + v], p_idx));
    }

    // 6. Write Wavefront OBJ with clean outward vertex normals (front +n, back -n) and optional UVs
    let mut obj = String::with_capacity(all_verts.len() * 48 + out_tris.len() * 32 + 256);
    let _ = writeln!(
        obj,
        "# mrelay_garment_core v0.4.0 Watertight Thick OBJ (verts={}, tris={}, front={}, back={}, rim={})",
        all_verts.len(),
        out_tris.len(),
        tris.len(),
        tris.len(),
        2 * boundary_edges.len()
    );

    for v in &all_verts {
        let _ = writeln!(obj, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2]);
    }

    let has_uvs = uvs.is_some_and(|u| u.len() == n);
    if let Some(uv_slice) = uvs.filter(|u| u.len() == n) {
        for uv in uv_slice {
            let _ = writeln!(obj, "vt {:.6} {:.6}", uv[0], uv[1]);
        }
        // Back surface shares the same UV coordinates (indices n+1..2n)
        for uv in uv_slice {
            let _ = writeln!(obj, "vt {:.6} {:.6}", uv[0], uv[1]);
        }
    }

    for nrm in &front_normals {
        let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", nrm[0], nrm[1], nrm[2]);
    }
    for nrm in &front_normals {
        let _ = writeln!(obj, "vn {:.6} {:.6} {:.6}", -nrm[0], -nrm[1], -nrm[2]);
    }

    // Group faces by panel when panel_ids are supplied
    let num_groups = panel_ids.len().max(1);
    for g in 0..num_groups {
        let g_name = panel_ids
            .get(g)
            .map(String::as_str)
            .unwrap_or("garment_thick");
        let _ = writeln!(obj, "g {g_name}");
        for &(tri, p_idx) in &out_tris {
            if num_groups > 1 && p_idx != g {
                continue;
            }
            let (i0, i1, i2) = (tri[0] + 1, tri[1] + 1, tri[2] + 1);
            if has_uvs {
                let _ = writeln!(obj, "f {i0}/{i0}/{i0} {i1}/{i1}/{i1} {i2}/{i2}/{i2}");
            } else {
                let _ = writeln!(obj, "f {i0}//{i0} {i1}//{i1} {i2}//{i2}");
            }
        }
    }

    obj
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rect_panel(id: &str, w: f32, h: f32) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
            fabric: "cotton_poplin".into(),
            outer_loop: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            named_edges: vec![
                NamedEdge {
                    name: "bottom".into(),
                    vertex_indices: vec![0, 1],
                },
                NamedEdge {
                    name: "right".into(),
                    vertex_indices: vec![1, 2],
                },
                NamedEdge {
                    name: "top".into(),
                    vertex_indices: vec![2, 3],
                },
                NamedEdge {
                    name: "left".into(),
                    vertex_indices: vec![3, 0],
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn test_heal_dirty_dxf_inches_loose_lines_cw_cut_sew_and_cdt_zero_slivers() {
        // Construct a messy DXF in inches (no $INSUNITS, arbitrary non-AAMA layers):
        // - Outer Cut loop: 16" x 22" (0.4064m x 0.5588m) as CW LWPOLYLINE with duplicate vertex & 0.01" (0.25mm) micro-edge
        // - Inner Sew loop: 15" x 21" (~0.5" = 12.7mm inset) built from 4 loose LINE segments with a 0.05" (~1.27mm) open gap
        // - TEXT piece label inside
        let dirty_dxf = "\
0
SECTION
2
ENTITIES
0
LWPOLYLINE
8
MY_CUSTOM_CUT_LAYER
70
1
10
0.0
20
0.0
10
0.0
20
22.0
10
0.0
20
22.0
10
0.01
20
22.0
10
16.0
20
22.0
10
16.0
20
0.0
0
LINE
8
RAW_SEW_LOOSE
10
0.5
20
0.5
11
15.5
21
0.5
0
LINE
8
RAW_SEW_LOOSE
10
15.5
20
0.55
11
15.5
21
21.5
0
LINE
8
RAW_SEW_LOOSE
10
15.5
20
21.5
11
0.5
21
21.5
0
LINE
8
RAW_SEW_LOOSE
10
0.5
20
21.5
11
0.5
21
0.55
0
TEXT
8
LABELS
10
8.0
20
11.0
1
Front Bodice
0
ENDSEC
0
EOF
";
        let (panels, report) =
            import_dirty_dxf_with_heal(dirty_dxf, None, 0.0).expect("dirty DXF should heal");
        assert_eq!(report.inferred_unit, "inch");
        assert!((report.scale_to_m - 0.0254).abs() < 1e-6);
        assert_eq!(panels.len(), 1);
        assert_eq!(panels[0].id, "front_bodice");
        assert!(report.dedup_vertices >= 1, "expected dedup_vertices >= 1");
        assert!(report.closed_gaps >= 1, "expected closed_gaps >= 1");
        assert!(
            report.removed_micro_edges >= 1,
            "expected removed_micro_edges >= 1"
        );
        assert!(
            report.fixed_winding_count >= 1,
            "expected CW outer loop to be fixed to CCW"
        );
        assert_eq!(report.separated_cut_sew_count, 1);
        assert!(!panels[0].cut_loop.is_empty());
        assert!(
            (panels[0].seam_allowance_default_mm - 12.7).abs() < 1.5,
            "expected ~12.7mm inferred seam allowance, got {}",
            panels[0].seam_allowance_default_mm
        );
        assert!(signed_area_2d(&panels[0].outer_loop) > 0.15);
        assert_eq!(panels[0].named_edges.len(), 4);

        // Verify Ruppert CDT meshing on the healed panel produces 0 slivers (< 10 deg)
        let mesh = garment_mesh::mesh_panel(&panels[0]).expect("healed panel must mesh cleanly");
        assert!(mesh.triangles.len() > 10);
        let quality = mesh.inspect_quality();
        assert_eq!(
            quality.sliver_count_lt_10deg, 0,
            "healed DXF panel should produce 0 CDT slivers < 10 deg"
        );
    }

    #[test]
    fn test_heal_raw_polygon_clips_bowtie_self_intersection() {
        // Square with a bowtie crossing on the right edge
        let bowtie = vec![
            [0.0, 0.0],
            [0.4, 0.0],
            [0.4, 0.4],
            [0.45, 0.15],
            [0.35, 0.15],
            [0.4, 0.42],
            [0.0, 0.4],
        ];
        let (healed, stats) =
            heal_raw_polygon(&bowtie, 0.002, 0.0005, 0.0).expect("bowtie should heal");
        assert!(stats.clipped_bowties >= 1);
        assert!(signed_area_2d(&healed) > 0.05);
        assert!(!crate::ops::has_self_intersections(&healed));
    }

    #[test]
    fn test_layer_clone_under_and_over() {
        let base = sample_rect_panel("front_shell", 0.35, 0.50);
        let lining = layer_clone_panel(&base, "under", "front_lining").unwrap();
        let overlay = layer_clone_panel(&base, "over", "front_overlay").unwrap();
        assert_eq!(lining.layer, -1);
        assert_eq!(overlay.layer, 1);
        assert_eq!(lining.outer_loop, base.outer_loop);
        assert!(matches!(
            lining.arrange,
            Some(ArrangeSpecV2::LayerClone {
                mode: SuperimposeMode::Under,
                ..
            })
        ));
        assert!(matches!(
            overlay.arrange,
            Some(ArrangeSpecV2::LayerClone {
                mode: SuperimposeMode::Over,
                ..
            })
        ));
    }

    #[test]
    fn test_generate_topstitch_twin_row_inward() {
        let panel = sample_rect_panel("front", 0.40, 0.50);
        let spec = TopstitchSpec {
            id: "ts_hem".into(),
            panel_id: "front".into(),
            edge_name: "bottom".into(),
            offset_mm: 5.0,
            stitch_length_mm: 10.0,
            rows: 2,
            row_spacing_mm: 6.0,
            color_hex: "#d4af37".into(),
        };
        let dashes = generate_topstitch_polylines(&panel, &spec).unwrap();
        assert!(dashes.len() >= 40, "expected >= 40 twin-row dashes");
        // Verify every dash point lies strictly inside the panel at y ~ 0.005m or 0.011m
        for dash in &dashes {
            for &pt in dash {
                assert!(pt[1] > 0.004 && pt[1] < 0.012, "unexpected y={}", pt[1]);
                assert!(point_in_poly_2d(pt, &panel.outer_loop));
            }
        }
    }

    #[test]
    fn test_pack_panel_uvs_zero_overlap_and_aspect_preserved() {
        let panels = vec![
            sample_rect_panel("front", 0.42, 0.62),
            sample_rect_panel("back", 0.44, 0.64),
            sample_rect_panel("sleeve_l", 0.34, 0.58),
            sample_rect_panel("sleeve_r", 0.34, 0.58),
            sample_rect_panel("collar", 0.42, 0.09),
            sample_rect_panel("pocket", 0.14, 0.16),
        ];
        let res = pack_panel_uvs(&panels, 0.01).expect("UV pack should succeed");
        assert_eq!(res.panel_uvs.len(), panels.len());
        assert!(res.utilization > 0.25 && res.utilization <= 1.0);

        for (i, a) in res.panel_uvs.iter().enumerate() {
            assert!(a.uv_min[0] >= 0.0 && a.uv_max[0] <= 1.0 + 1e-6);
            assert!(a.uv_min[1] >= 0.0 && a.uv_max[1] <= 1.0 + 1e-6);
            let uv_w = a.uv_max[0] - a.uv_min[0];
            let uv_h = a.uv_max[1] - a.uv_min[1];
            let expected_ar = if a.rotated_90 {
                a.source_height_m / a.source_width_m
            } else {
                a.source_width_m / a.source_height_m
            };
            let actual_ar = uv_w / uv_h;
            assert!(
                (actual_ar - expected_ar).abs() < 1e-4,
                "aspect ratio mismatch for {}: actual={actual_ar}, expected={expected_ar}",
                a.panel_id
            );

            for b in res.panel_uvs.iter().skip(i + 1) {
                let sep_x = a.uv_max[0] <= b.uv_min[0] + 1e-6 || b.uv_max[0] <= a.uv_min[0] + 1e-6;
                let sep_y = a.uv_max[1] <= b.uv_min[1] + 1e-6 || b.uv_max[1] <= a.uv_min[1] + 1e-6;
                assert!(
                    sep_x || sep_y,
                    "overlap detected between {} and {}",
                    a.panel_id,
                    b.panel_id
                );
            }
        }
    }

    #[test]
    fn test_export_thick_obj_watertight_manifold_and_exact_tri_count() {
        // Simple 2-triangle quad sheet (4 vertices, 4 boundary edges)
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let obj = export_thick_obj(
            &verts,
            &tris,
            &["swatch".to_string()],
            &[0],
            &[2.0],
            Some(&uvs),
        );

        // Parse back vertices, normals, and faces to prove watertight manifold & 2*F + F_rim = 4 + 8 = 12 tris
        let mut parsed_v = Vec::new();
        let mut parsed_vn = Vec::new();
        let mut parsed_f: Vec<[usize; 3]> = Vec::new();
        for line in obj.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            match parts[0] {
                "v" => {
                    let x: f32 = parts[1].parse().unwrap();
                    let y: f32 = parts[2].parse().unwrap();
                    let z: f32 = parts[3].parse().unwrap();
                    assert!(x.is_finite() && y.is_finite() && z.is_finite());
                    parsed_v.push([x, y, z]);
                }
                "vn" => {
                    let x: f32 = parts[1].parse().unwrap();
                    let y: f32 = parts[2].parse().unwrap();
                    let z: f32 = parts[3].parse().unwrap();
                    assert!(x.is_finite() && y.is_finite() && z.is_finite());
                    parsed_vn.push([x, y, z]);
                }
                "f" => {
                    let parse_i = |tok: &str| tok.split('/').next().unwrap().parse::<usize>().unwrap() - 1;
                    parsed_f.push([parse_i(parts[1]), parse_i(parts[2]), parse_i(parts[3])]);
                }
                _ => {}
            }
        }

        assert_eq!(parsed_v.len(), 8);
        assert_eq!(parsed_vn.len(), 8);
        // 2 front + 2 back + 4 boundary edges * 2 rim tris = 12 triangles
        assert_eq!(parsed_f.len(), 12);

        // Prove watertight 2-manifold: every directed half-edge (u, v) occurs exactly once AND has twin (v, u)
        let mut half_edges: HashMap<(usize, usize), usize> = HashMap::new();
        for &[a, b, c] in &parsed_f {
            for e in [(a, b), (b, c), (c, a)] {
                *half_edges.entry(e).or_insert(0) += 1;
            }
        }
        for (&(u, v), &cnt) in &half_edges {
            assert_eq!(cnt, 1, "non-manifold duplicate half-edge ({u}, {v})");
            assert_eq!(
                half_edges.get(&(v, u)).copied().unwrap_or(0),
                1,
                "open boundary edge ({u}, {v}) — Thick OBJ is not watertight!"
            );
        }

        // Verify positive signed volume (outward normals) = 1.0 * 1.0 * 0.002 = 0.002 m^3
        let mut vol6 = 0.0_f64;
        for &[a, b, c] in &parsed_f {
            let p0 = parsed_v[a];
            let p1 = parsed_v[b];
            let p2 = parsed_v[c];
            let cx = (p1[1] as f64) * (p2[2] as f64) - (p1[2] as f64) * (p2[1] as f64);
            let cy = (p1[2] as f64) * (p2[0] as f64) - (p1[0] as f64) * (p2[2] as f64);
            let cz = (p1[0] as f64) * (p2[1] as f64) - (p1[1] as f64) * (p2[0] as f64);
            vol6 += (p0[0] as f64) * cx + (p0[1] as f64) * cy + (p0[2] as f64) * cz;
        }
        let volume = vol6 / 6.0;
        assert!(
            (volume - 0.002).abs() < 1e-5,
            "expected watertight outward volume 0.002 m^3, got {volume}"
        );
    }
}
