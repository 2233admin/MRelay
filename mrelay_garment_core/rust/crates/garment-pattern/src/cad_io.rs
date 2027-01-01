//! Industrial CAD I/O in pure Rust:
//! 1. Bidirectional AAMA / ASTM D6673 `.dxf` Import & Export:
//!    - `BLOCKS` / `INSERT` per-panel instancing (plus flat `ENTITIES`-only DXF import)
//!    - `ARC`, `LWPOLYLINE` / `POLYLINE` bulge (`42`), and `SPLINE` (quadratic/cubic B-spline/Bézier)
//!    - Standard layers: `1` (Cut/Outer), `4` (Notches), `7` (Grainline), `8` (Internal lines),
//!      `11` (Holes), `14` (Sew line), `19` (Piece Name annotation); mm units (`$INSUNITS = 4`)
//! 2. ASTM D6673 `.rul` Grading Rule Table Export & Import (`export_grading_rul`, `import_grading_rul`).
//! 3. OBJ UV Inverse 2D Pattern & Automatic Sewing Seam Extraction (`v` / `vt` / `f`).

use crate::PatternError;
use crate::ops::{clean_loop_ccw, point_in_poly_2d, signed_area_2d};
use garment_ir::{
    AnchorPoint2D, CurveEdge, CurveSegmentKind, EdgeRef, GradingTableSpec, InternalLine, MeshMode,
    NamedEdge, NotchShape, NotchSpec, PanelSpecV2, PointGradeRule, ReverseMode, SeamSpecV2,
    SeamType, SublayerOrder,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

// ============================================================================
// Parametric Curve & Geometry Helpers (self-contained for CAD I/O)
// ============================================================================

#[inline]
fn dist_2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Tessellate a circular arc from `p0` to `p1` defined by DXF bulge `b = tan(sweep / 4)`.
/// Returns points from `p0` to `p1` inclusive.
fn tessellate_arc_bulge(p0: [f32; 2], p1: [f32; 2], bulge: f32) -> Vec<[f32; 2]> {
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

fn tessellate_quad_bezier(p0: [f32; 2], ctrl: [f32; 2], p1: [f32; 2], steps: usize) -> Vec<[f32; 2]> {
    let n = steps.max(4);
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let u = 1.0 - t;
        let x = u * u * p0[0] + 2.0 * u * t * ctrl[0] + t * t * p1[0];
        let y = u * u * p0[1] + 2.0 * u * t * ctrl[1] + t * t * p1[1];
        pts.push([x, y]);
    }
    pts
}

fn tessellate_cubic_bezier(
    p0: [f32; 2],
    ctrl1: [f32; 2],
    ctrl2: [f32; 2],
    p1: [f32; 2],
    steps: usize,
) -> Vec<[f32; 2]> {
    let n = steps.max(6);
    let mut pts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = k as f32 / n as f32;
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let x = u2 * u * p0[0] + 3.0 * u2 * t * ctrl1[0] + 3.0 * u * t2 * ctrl2[0] + t2 * t * p1[0];
        let y = u2 * u * p0[1] + 3.0 * u2 * t * ctrl1[1] + 3.0 * u * t2 * ctrl2[1] + t2 * t * p1[1];
        pts.push([x, y]);
    }
    pts
}

/// Evaluate a clamped B-spline curve at parameter `t` using Cox-de Boor recursion.
fn eval_bspline_point(degree: usize, knots: &[f32], ctrl_pts: &[[f32; 2]], t: f32) -> [f32; 2] {
    let n = ctrl_pts.len();
    if n == 0 {
        return [0.0, 0.0];
    }
    if n == 1 || degree == 0 {
        return ctrl_pts[0];
    }
    let p = degree.min(n - 1);
    if knots.len() < n + p + 1 {
        // Fallback uniform clamped knot vector
        let idx = ((t.clamp(0.0, 1.0) * (n - 1) as f32).round() as usize).min(n - 1);
        return ctrl_pts[idx];
    }
    let t_min = knots[p];
    let t_max = knots[n];
    let tc = t.clamp(t_min, t_max);

    // Find knot span k such that knots[k] <= tc < knots[k+1]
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

    let mut d: Vec<[f32; 2]> = (0..=p).map(|j| ctrl_pts[k + j - p]).collect();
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

fn tessellate_bspline(
    degree: usize,
    knots: &[f32],
    ctrl_pts: &[[f32; 2]],
    samples: usize,
) -> Vec<[f32; 2]> {
    let n = ctrl_pts.len();
    if n < 2 {
        return ctrl_pts.to_vec();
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
    let steps = samples.max(8);
    let mut out = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let t = t0 + (t1 - t0) * (k as f32 / steps as f32);
        out.push(eval_bspline_point(p, &owned_knots, ctrl_pts, t));
    }
    out
}

/// Sample position and unit tangent at normalized arc length `u in [0, 1]` along an open polyline.
fn sample_polyline_at_u(pts: &[[f32; 2]], u: f32) -> ([f32; 2], [f32; 2]) {
    if pts.is_empty() {
        return ([0.0, 0.0], [1.0, 0.0]);
    }
    if pts.len() == 1 {
        return (pts[0], [1.0, 0.0]);
    }
    let mut cum = vec![0.0_f32; pts.len()];
    for i in 1..pts.len() {
        cum[i] = cum[i - 1] + dist_2d(pts[i - 1], pts[i]);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total < 1e-8 {
        return (pts[0], [1.0, 0.0]);
    }
    let target = u.clamp(0.0, 1.0) * total;
    for i in 0..pts.len() - 1 {
        let seg_len = cum[i + 1] - cum[i];
        if seg_len < 1e-9 {
            continue;
        }
        if target <= cum[i + 1] + 1e-7 || i == pts.len() - 2 {
            let alpha = ((target - cum[i]) / seg_len).clamp(0.0, 1.0);
            let a = pts[i];
            let b = pts[i + 1];
            let pos = [a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1])];
            let tx = (b[0] - a[0]) / seg_len;
            let ty = (b[1] - a[1]) / seg_len;
            return (pos, [tx, ty]);
        }
    }
    let last = pts.len() - 1;
    let d = dist_2d(pts[last - 1], pts[last]).max(1e-8);
    (
        pts[last],
        [(pts[last][0] - pts[last - 1][0]) / d, (pts[last][1] - pts[last - 1][1]) / d],
    )
}

/// Project point `p` onto a polyline; returns `(min_dist, normalized_u, total_length)`.
fn project_point_onto_polyline(p: [f32; 2], pts: &[[f32; 2]]) -> (f32, f32, f32) {
    if pts.len() < 2 {
        return (f32::INFINITY, 0.0, 0.0);
    }
    let mut cum = vec![0.0_f32; pts.len()];
    for i in 1..pts.len() {
        cum[i] = cum[i - 1] + dist_2d(pts[i - 1], pts[i]);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total < 1e-9 {
        return (dist_2d(p, pts[0]), 0.0, 0.0);
    }
    let mut best_d = f32::INFINITY;
    let mut best_s = 0.0_f32;
    for i in 0..pts.len() - 1 {
        let a = pts[i];
        let b = pts[i + 1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len2 = dx * dx + dy * dy;
        let alpha = if len2 > 1e-12 {
            (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = [a[0] + alpha * dx, a[1] + alpha * dy];
        let d = dist_2d(p, proj);
        if d < best_d {
            best_d = d;
            best_s = cum[i] + alpha * len2.sqrt();
        }
    }
    (best_d, (best_s / total).clamp(0.0, 1.0), total)
}

fn edge_polyline_points(panel: &PanelSpecV2, edge_name: &str) -> Option<Vec<[f32; 2]>> {
    if let Some(ne) = panel.named_edges.iter().find(|e| e.name == edge_name) {
        let pts: Vec<[f32; 2]> = ne
            .vertex_indices
            .iter()
            .filter_map(|&vi| panel.outer_loop.get(vi).copied())
            .collect();
        if pts.len() >= 2 {
            return Some(pts);
        }
    }
    if let Some(ce) = panel
        .curve_edges
        .iter()
        .find(|e| e.id == edge_name || e.name == edge_name)
    {
        let a0 = panel.anchors.iter().find(|a| a.id == ce.start_anchor)?;
        let a1 = panel.anchors.iter().find(|a| a.id == ce.end_anchor)?;
        let pts = match ce.curve {
            CurveSegmentKind::Line => vec![a0.pos, a1.pos],
            CurveSegmentKind::Arc { bulge } => tessellate_arc_bulge(a0.pos, a1.pos, bulge),
            CurveSegmentKind::QuadraticBezier { ctrl } => {
                tessellate_quad_bezier(a0.pos, ctrl, a1.pos, 16)
            }
            CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
                tessellate_cubic_bezier(a0.pos, ctrl1, ctrl2, a1.pos, 20)
            }
        };
        if pts.len() >= 2 {
            return Some(pts);
        }
    }
    None
}

// ============================================================================
// AAMA / ASTM D6673 DXF Export (BLOCKS + INSERT, Bulge, SPLINE, Layers 1/4/7/8/11/14/19)
// ============================================================================

fn write_lwpolyline_mm(
    out: &mut String,
    layer: &str,
    pts: &[[f32; 2]],
    closed: bool,
    to_mm: &impl Fn([f32; 2]) -> (f32, f32),
) {
    let flag = if closed { 1 } else { 0 };
    let _ = writeln!(out, "0\nLWPOLYLINE\n8\n{layer}\n90\n{}\n70\n{flag}", pts.len());
    for &p in pts {
        let (x, y) = to_mm(p);
        let _ = writeln!(out, "10\n{x:.4}\n20\n{y:.4}");
    }
}

fn write_curve_boundary_mm(
    out: &mut String,
    layer: &str,
    panel: &PanelSpecV2,
    to_mm: &impl Fn([f32; 2]) -> (f32, f32),
) {
    let anchor_map: HashMap<&str, [f32; 2]> =
        panel.anchors.iter().map(|a| (a.id.as_str(), a.pos)).collect();
    let valid_brep = !panel.curve_edges.is_empty()
        && panel.curve_edges.iter().all(|e| {
            anchor_map.contains_key(e.start_anchor.as_str())
                && anchor_map.contains_key(e.end_anchor.as_str())
        });

    if !valid_brep {
        write_lwpolyline_mm(out, layer, &panel.outer_loop, true, to_mm);
        return;
    }

    let n = panel.curve_edges.len();
    let is_closed_chain = (0..n)
        .all(|i| panel.curve_edges[i].end_anchor == panel.curve_edges[(i + 1) % n].start_anchor);
    let has_bezier = panel.curve_edges.iter().any(|e| {
        matches!(
            e.curve,
            CurveSegmentKind::QuadraticBezier { .. } | CurveSegmentKind::CubicBezier { .. }
        )
    });

    if is_closed_chain && !has_bezier {
        // Export as a single closed LWPOLYLINE with DXF bulge code 42 on Arc segments
        let _ = writeln!(out, "0\nLWPOLYLINE\n8\n{layer}\n90\n{n}\n70\n1");
        for edge in &panel.curve_edges {
            let p0 = anchor_map[edge.start_anchor.as_str()];
            let (x, y) = to_mm(p0);
            let _ = writeln!(out, "10\n{x:.4}\n20\n{y:.4}");
            if let CurveSegmentKind::Arc { bulge } = edge.curve
                && bulge.is_finite()
                && bulge.abs() > 1e-6
            {
                let _ = writeln!(out, "42\n{bulge:.6}");
            }
        }
        return;
    }

    // Mixed parametric B-Rep with Bezier splines: export LINE, 2-vertex bulge LWPOLYLINE, and SPLINE
    for edge in &panel.curve_edges {
        let p0 = anchor_map[edge.start_anchor.as_str()];
        let p1 = anchor_map[edge.end_anchor.as_str()];
        let (x0, y0) = to_mm(p0);
        let (x1, y1) = to_mm(p1);
        match edge.curve {
            CurveSegmentKind::Line => {
                let _ = writeln!(
                    out,
                    "0\nLINE\n8\n{layer}\n10\n{x0:.4}\n20\n{y0:.4}\n11\n{x1:.4}\n21\n{y1:.4}"
                );
            }
            CurveSegmentKind::Arc { bulge } => {
                let _ = writeln!(out, "0\nLWPOLYLINE\n8\n{layer}\n90\n2\n70\n0");
                let _ = writeln!(out, "10\n{x0:.4}\n20\n{y0:.4}");
                if bulge.is_finite() && bulge.abs() > 1e-6 {
                    let _ = writeln!(out, "42\n{bulge:.6}");
                }
                let _ = writeln!(out, "10\n{x1:.4}\n20\n{y1:.4}");
            }
            CurveSegmentKind::QuadraticBezier { ctrl } => {
                let (cx, cy) = to_mm(ctrl);
                let _ = writeln!(
                    out,
                    "0\nSPLINE\n8\n{layer}\n70\n8\n71\n2\n72\n6\n73\n3\n74\n0"
                );
                for k in [0.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0] {
                    let _ = writeln!(out, "40\n{k:.4}");
                }
                let _ = writeln!(out, "10\n{x0:.4}\n20\n{y0:.4}");
                let _ = writeln!(out, "10\n{cx:.4}\n20\n{cy:.4}");
                let _ = writeln!(out, "10\n{x1:.4}\n20\n{y1:.4}");
            }
            CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
                let (c1x, c1y) = to_mm(ctrl1);
                let (c2x, c2y) = to_mm(ctrl2);
                let _ = writeln!(
                    out,
                    "0\nSPLINE\n8\n{layer}\n70\n8\n71\n3\n72\n8\n73\n4\n74\n0"
                );
                for k in [0.0_f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] {
                    let _ = writeln!(out, "40\n{k:.4}");
                }
                let _ = writeln!(out, "10\n{x0:.4}\n20\n{y0:.4}");
                let _ = writeln!(out, "10\n{c1x:.4}\n20\n{c1y:.4}");
                let _ = writeln!(out, "10\n{c2x:.4}\n20\n{c2y:.4}");
                let _ = writeln!(out, "10\n{x1:.4}\n20\n{y1:.4}");
            }
        }
    }
}

/// Export `PanelSpecV2` list to an industrial AAMA / ASTM D6673 compliant ASCII `.dxf` string.
///
/// Each panel is authored as a named `BLOCK` inside `SECTION / BLOCKS` and placed via `INSERT`
/// inside `SECTION / ENTITIES` without overlap (mm units, `$INSUNITS = 4`).
///
/// Standard AAMA/ASTM D6673 layers used:
/// - Layer `1`: Cut boundary (`LWPOLYLINE` / `SPLINE` / bulge `42`); equals `cut_loop` when non-empty, else `outer_loop`
/// - Layer `4`: Tailoring notches (`LINE` ticks perpendicular to the boundary edge)
/// - Layer `7`: Grainline (`LINE`, mm)
/// - Layer `8`: Internal lines / fold lines / darts (`LWPOLYLINE`, open, mm)
/// - Layer `11`: Interior cutouts / holes (`LWPOLYLINE`, closed, mm)
/// - Layer `14`: Sew Line (emitted whenever `cut_loop` is non-empty so Cut and Sew lines remain distinct)
/// - Layer `19`: Pattern ID annotation (`TEXT`, mm)
pub fn export_panels_to_aama_dxf(panels: &[PanelSpecV2]) -> String {
    let mut out = String::with_capacity(panels.len() * 1536 + 512);
    let _ = writeln!(out, "0\nSECTION\n2\nHEADER");
    let _ = writeln!(out, "9\n$INSUNITS\n70\n4"); // 4 = millimeters (ASTM D6673)
    let _ = writeln!(out, "0\nENDSEC");

    // SECTION / BLOCKS — one named BLOCK per valid panel
    let _ = writeln!(out, "0\nSECTION\n2\nBLOCKS");

    let mut placements: Vec<(String, f32, f32)> = Vec::with_capacity(panels.len());
    let mut used_block_names: HashSet<String> = HashSet::new();
    let mut cursor_x_mm = 0.0_f32;

    for (idx, panel) in panels.iter().enumerate() {
        if panel.outer_loop.len() < 3 {
            continue;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &p in panel.outer_loop.iter().chain(panel.cut_loop.iter()) {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }

        let base_name = if panel.id.trim().is_empty() {
            format!("panel_{idx}")
        } else {
            panel.id.trim().replace(' ', "_")
        };
        let mut block_name = base_name.clone();
        let mut suffix = 1usize;
        while !used_block_names.insert(block_name.clone()) {
            block_name = format!("{base_name}_{suffix}");
            suffix += 1;
        }

        // Block-local coordinates shifted so panel lower-left sits at (0, 0) mm
        let shift_x = -min_x * 1000.0;
        let shift_y = -min_y * 1000.0;
        let to_mm = |p: [f32; 2]| -> (f32, f32) { (p[0] * 1000.0 + shift_x, p[1] * 1000.0 + shift_y) };

        let _ = writeln!(
            out,
            "0\nBLOCK\n8\n0\n2\n{block_name}\n70\n0\n10\n0.0000\n20\n0.0000\n30\n0.0000\n3\n{block_name}"
        );

        // Layer 1 (Cut Line) and Layer 14 (Sew Line)
        if panel.cut_loop.len() >= 3 {
            write_lwpolyline_mm(&mut out, "1", &panel.cut_loop, true, &to_mm);
            write_curve_boundary_mm(&mut out, "14", panel, &to_mm);
        } else {
            write_curve_boundary_mm(&mut out, "1", panel, &to_mm);
        }

        // Layer 11: Cutout holes
        for hole in &panel.holes {
            if hole.len() < 3 {
                continue;
            }
            write_lwpolyline_mm(&mut out, "11", hole, true, &to_mm);
        }

        // Layer 8: Internal lines / darts / pleats
        for il in &panel.internal_lines {
            if il.points_2d.len() < 2 {
                continue;
            }
            write_lwpolyline_mm(&mut out, "8", &il.points_2d, false, &to_mm);
        }

        // Layer 4: Tailoring notches (tick LINE perpendicular to the boundary edge)
        for notch in &panel.notches {
            let edge_pts = edge_polyline_points(panel, &notch.edge);
            if let Some(pts) = edge_pts {
                let (p, tan) = sample_polyline_at_u(&pts, notch.u);
                // Inward perpendicular for CCW boundary loop
                let n_in = [-tan[1], tan[0]];
                let depth_m = notch.depth_mm.max(1.0) * 1e-3;
                let cnt = notch.count.max(1) as usize;
                let spacing_m = notch.width_mm.clamp(1.0, 4.0) * 1e-3;
                for k in 0..cnt {
                    let off = (k as f32 - 0.5 * (cnt - 1) as f32) * spacing_m;
                    let s = [p[0] + off * tan[0], p[1] + off * tan[1]];
                    let e = [s[0] + depth_m * n_in[0], s[1] + depth_m * n_in[1]];
                    let (x0, y0) = to_mm(s);
                    let (x1, y1) = to_mm(e);
                    let _ = writeln!(
                        out,
                        "0\nLINE\n8\n4\n10\n{x0:.4}\n20\n{y0:.4}\n11\n{x1:.4}\n21\n{y1:.4}"
                    );
                }
            }
        }

        // Layer 7: Grainline (100 mm line centered in panel oriented along grain_deg)
        let cx = 0.5 * (min_x + max_x) * 1000.0 + shift_x;
        let cy = 0.5 * (min_y + max_y) * 1000.0 + shift_y;
        let g = (panel.grain_deg + 90.0).to_radians();
        let half_g = 50.0_f32;
        let (x0, y0) = (cx - half_g * g.cos(), cy - half_g * g.sin());
        let (x1, y1) = (cx + half_g * g.cos(), cy + half_g * g.sin());
        let _ = writeln!(
            out,
            "0\nLINE\n8\n7\n10\n{x0:.4}\n20\n{y0:.4}\n11\n{x1:.4}\n21\n{y1:.4}"
        );

        // Layer 19: Pattern Name annotation
        let _ = writeln!(
            out,
            "0\nTEXT\n8\n19\n10\n{cx:.4}\n20\n{cy:.4}\n40\n12.0\n1\nPiece Name: {}",
            panel.id
        );

        let _ = writeln!(out, "0\nENDBLK\n8\n0");

        placements.push((block_name, cursor_x_mm, 0.0));
        cursor_x_mm += (max_x - min_x) * 1000.0 + 80.0;
    }

    let _ = writeln!(out, "0\nENDSEC");

    // SECTION / ENTITIES — INSERT each panel block at its non-overlapping layout offset
    let _ = writeln!(out, "0\nSECTION\n2\nENTITIES");
    for (block_name, tx, ty) in placements {
        let _ = writeln!(
            out,
            "0\nINSERT\n8\n0\n2\n{block_name}\n10\n{tx:.4}\n20\n{ty:.4}\n30\n0.0000\n41\n1.0\n42\n1.0\n43\n1.0\n50\n0.0"
        );
    }
    let _ = writeln!(out, "0\nENDSEC\n0\nEOF");
    out
}

// ============================================================================
// AAMA / ASTM D6673 DXF Import
// ============================================================================

#[derive(Debug, Clone)]
enum DxfEntity {
    LwPolyline {
        layer: String,
        closed: bool,
        verts: Vec<([f32; 2], f32)>, // (xy in meters, bulge)
    },
    Line {
        layer: String,
        p0: [f32; 2],
        p1: [f32; 2],
    },
    Arc {
        layer: String,
        center: [f32; 2],
        radius: f32,
        start_deg: f32,
        end_deg: f32,
    },
    Spline {
        layer: String,
        closed: bool,
        degree: usize,
        knots: Vec<f32>,
        ctrl_pts: Vec<[f32; 2]>,
        fit_pts: Vec<[f32; 2]>,
    },
    Point {
        layer: String,
        pos: [f32; 2],
    },
    Text {
        pos: [f32; 2],
        text: String,
    },
    Insert {
        block_name: String,
        tx: f32,
        ty: f32,
        sx: f32,
        sy: f32,
        rot_deg: f32,
    },
}

#[derive(Debug, Clone)]
struct DxfBlock {
    base_pt: [f32; 2],
    entities: Vec<DxfEntity>,
}

#[derive(Debug, Clone, Copy)]
struct InsertTransform {
    base: [f32; 2],
    tx: f32,
    ty: f32,
    sx: f32,
    sy: f32,
    rot_rad: f32,
}

impl InsertTransform {
    fn apply_pt(&self, p: [f32; 2]) -> [f32; 2] {
        let lx = (p[0] - self.base[0]) * self.sx;
        let ly = (p[1] - self.base[1]) * self.sy;
        let c = self.rot_rad.cos();
        let s = self.rot_rad.sin();
        [lx * c - ly * s + self.tx, lx * s + ly * c + self.ty]
    }

    fn is_uniform_scale(&self) -> bool {
        (self.sx.abs() - self.sy.abs()).abs() <= 1e-4 * self.sx.abs().max(1.0)
    }

    fn flips_handedness(&self) -> bool {
        self.sx * self.sy < 0.0
    }
}

fn transform_entity(ent: &DxfEntity, tf: &InsertTransform) -> DxfEntity {
    match ent {
        DxfEntity::LwPolyline { layer, closed, verts } => {
            if tf.is_uniform_scale() {
                let sign = if tf.flips_handedness() { -1.0 } else { 1.0 };
                let tv = verts
                    .iter()
                    .map(|&(p, b)| (tf.apply_pt(p), b * sign))
                    .collect();
                DxfEntity::LwPolyline {
                    layer: layer.clone(),
                    closed: *closed,
                    verts: tv,
                }
            } else {
                // Non-uniform scaling turns circular arcs into elliptical curves: tessellate first
                let mut out_v: Vec<([f32; 2], f32)> = Vec::new();
                let n = verts.len();
                let segs = if *closed { n } else { n.saturating_sub(1) };
                for k in 0..segs {
                    let (p0, b) = verts[k];
                    let (p1, _) = verts[(k + 1) % n];
                    if b.abs() > 1e-6 {
                        let arc_pts = tessellate_arc_bulge(p0, p1, b);
                        for &ap in &arc_pts[..arc_pts.len() - 1] {
                            out_v.push((tf.apply_pt(ap), 0.0));
                        }
                    } else {
                        out_v.push((tf.apply_pt(p0), 0.0));
                    }
                }
                if !*closed && let Some(&(last, _)) = verts.last() {
                    out_v.push((tf.apply_pt(last), 0.0));
                }
                DxfEntity::LwPolyline {
                    layer: layer.clone(),
                    closed: *closed,
                    verts: out_v,
                }
            }
        }
        DxfEntity::Line { layer, p0, p1 } => DxfEntity::Line {
            layer: layer.clone(),
            p0: tf.apply_pt(*p0),
            p1: tf.apply_pt(*p1),
        },
        DxfEntity::Arc {
            layer,
            center,
            radius,
            start_deg,
            end_deg,
        } => {
            let sweep_deg = arc_sweep_deg(*start_deg, *end_deg);
            let a0 = start_deg.to_radians();
            let a1 = (start_deg + sweep_deg).to_radians();
            let p0 = [center[0] + radius * a0.cos(), center[1] + radius * a0.sin()];
            let p1 = [center[0] + radius * a1.cos(), center[1] + radius * a1.sin()];
            let bulge = (sweep_deg.to_radians() * 0.25).tan();
            if tf.is_uniform_scale() {
                let sign = if tf.flips_handedness() { -1.0 } else { 1.0 };
                DxfEntity::LwPolyline {
                    layer: layer.clone(),
                    closed: false,
                    verts: vec![(tf.apply_pt(p0), bulge * sign), (tf.apply_pt(p1), 0.0)],
                }
            } else {
                let pts = tessellate_arc_bulge(p0, p1, bulge);
                DxfEntity::LwPolyline {
                    layer: layer.clone(),
                    closed: false,
                    verts: pts.into_iter().map(|p| (tf.apply_pt(p), 0.0)).collect(),
                }
            }
        }
        DxfEntity::Spline {
            layer,
            closed,
            degree,
            knots,
            ctrl_pts,
            fit_pts,
        } => DxfEntity::Spline {
            layer: layer.clone(),
            closed: *closed,
            degree: *degree,
            knots: knots.clone(),
            ctrl_pts: ctrl_pts.iter().map(|&p| tf.apply_pt(p)).collect(),
            fit_pts: fit_pts.iter().map(|&p| tf.apply_pt(p)).collect(),
        },
        DxfEntity::Point { layer, pos } => DxfEntity::Point {
            layer: layer.clone(),
            pos: tf.apply_pt(*pos),
        },
        DxfEntity::Text { pos, text } => DxfEntity::Text {
            pos: tf.apply_pt(*pos),
            text: text.clone(),
        },
        DxfEntity::Insert {
            block_name,
            tx,
            ty,
            sx,
            sy,
            rot_deg,
        } => {
            let p = tf.apply_pt([*tx, *ty]);
            DxfEntity::Insert {
                block_name: block_name.clone(),
                tx: p[0],
                ty: p[1],
                sx: sx * tf.sx,
                sy: sy * tf.sy,
                rot_deg: rot_deg + tf.rot_rad.to_degrees(),
            }
        }
    }
}

fn arc_sweep_deg(start_deg: f32, end_deg: f32) -> f32 {
    let d = (end_deg - start_deg).rem_euclid(360.0);
    if d < 1e-4 { 360.0 } else { d }
}

/// Parse DXF entities starting at `pairs[start..end]` until `end` or a stop marker (`ENDSEC`/`ENDBLK`).
fn parse_entities_slice(
    pairs: &[(i32, &str)],
    start: usize,
    end: usize,
    unit_scale_m: f32,
) -> Vec<DxfEntity> {
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        if pairs[i].0 != 0 {
            i += 1;
            continue;
        }
        let kind = pairs[i].1;
        if kind == "ENDSEC" || kind == "ENDBLK" || kind == "EOF" {
            break;
        }
        match kind {
            "LWPOLYLINE" => {
                let mut layer = "1".to_string();
                let mut flags = 0i32;
                let mut verts: Vec<([f32; 2], f32)> = Vec::new();
                let mut cur_x: Option<f32> = None;
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        8 => layer = pairs[i].1.to_string(),
                        70 => flags = pairs[i].1.parse().unwrap_or(0),
                        10 => cur_x = pairs[i].1.parse::<f32>().ok(),
                        20 => {
                            if let (Some(x), Ok(y)) = (cur_x.take(), pairs[i].1.parse::<f32>()) {
                                verts.push(([x * unit_scale_m, y * unit_scale_m], 0.0));
                            }
                        }
                        42 => {
                            if let (Some(last), Ok(b)) = (verts.last_mut(), pairs[i].1.parse::<f32>()) {
                                last.1 = b;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                if verts.len() >= 2 {
                    let closed = (flags & 1) != 0
                        || (verts.len() >= 3
                            && dist_2d(verts[0].0, verts.last().unwrap().0) < 1e-4);
                    // Drop duplicate closing vertex if explicitly repeated
                    if closed
                        && verts.len() >= 4
                        && dist_2d(verts[0].0, verts.last().unwrap().0) < 1e-4
                    {
                        verts.pop();
                    }
                    out.push(DxfEntity::LwPolyline {
                        layer,
                        closed,
                        verts,
                    });
                }
            }
            "POLYLINE" => {
                let mut layer = "1".to_string();
                let mut flags = 0i32;
                let mut verts: Vec<([f32; 2], f32)> = Vec::new();
                i += 1;
                while i < end {
                    if pairs[i].0 == 0 && pairs[i].1 == "SEQEND" {
                        i += 1;
                        while i < end && pairs[i].0 != 0 {
                            i += 1;
                        }
                        break;
                    }
                    if pairs[i].0 == 8 && verts.is_empty() {
                        layer = pairs[i].1.to_string();
                    }
                    if pairs[i].0 == 70 && verts.is_empty() {
                        flags = pairs[i].1.parse().unwrap_or(0);
                    }
                    if pairs[i].0 == 0 && pairs[i].1 == "VERTEX" {
                        let mut vx = 0.0_f32;
                        let mut vy = 0.0_f32;
                        let mut bulge = 0.0_f32;
                        let mut got_x = false;
                        let mut got_y = false;
                        i += 1;
                        while i < end && pairs[i].0 != 0 {
                            match pairs[i].0 {
                                10 => {
                                    if let Ok(x) = pairs[i].1.parse::<f32>() {
                                        vx = x * unit_scale_m;
                                        got_x = true;
                                    }
                                }
                                20 => {
                                    if let Ok(y) = pairs[i].1.parse::<f32>() {
                                        vy = y * unit_scale_m;
                                        got_y = true;
                                    }
                                }
                                42 => {
                                    if let Ok(b) = pairs[i].1.parse::<f32>() {
                                        bulge = b;
                                    }
                                }
                                _ => {}
                            }
                            i += 1;
                        }
                        if got_x && got_y {
                            verts.push(([vx, vy], bulge));
                        }
                        continue;
                    }
                    i += 1;
                }
                if verts.len() >= 2 {
                    let closed = (flags & 1) != 0
                        || (verts.len() >= 3
                            && dist_2d(verts[0].0, verts.last().unwrap().0) < 1e-4);
                    if closed
                        && verts.len() >= 4
                        && dist_2d(verts[0].0, verts.last().unwrap().0) < 1e-4
                    {
                        verts.pop();
                    }
                    out.push(DxfEntity::LwPolyline {
                        layer,
                        closed,
                        verts,
                    });
                }
            }
            "LINE" => {
                let mut layer = "1".to_string();
                let (mut x0, mut y0, mut x1, mut y1) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        8 => layer = pairs[i].1.to_string(),
                        10 => x0 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        20 => y0 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        11 => x1 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        21 => y1 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        _ => {}
                    }
                    i += 1;
                }
                out.push(DxfEntity::Line {
                    layer,
                    p0: [x0, y0],
                    p1: [x1, y1],
                });
            }
            "ARC" => {
                let mut layer = "1".to_string();
                let (mut cx, mut cy, mut r) = (0.0_f32, 0.0_f32, 0.0_f32);
                let (mut s_deg, mut e_deg) = (0.0_f32, 0.0_f32);
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        8 => layer = pairs[i].1.to_string(),
                        10 => cx = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        20 => cy = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        40 => r = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        50 => s_deg = pairs[i].1.parse().unwrap_or(0.0),
                        51 => e_deg = pairs[i].1.parse().unwrap_or(0.0),
                        _ => {}
                    }
                    i += 1;
                }
                if r > 1e-7 {
                    out.push(DxfEntity::Arc {
                        layer,
                        center: [cx, cy],
                        radius: r,
                        start_deg: s_deg,
                        end_deg: e_deg,
                    });
                }
            }
            "SPLINE" => {
                let mut layer = "1".to_string();
                let mut flags = 0i32;
                let mut degree = 3usize;
                let mut knots: Vec<f32> = Vec::new();
                let mut ctrl_pts: Vec<[f32; 2]> = Vec::new();
                let mut fit_pts: Vec<[f32; 2]> = Vec::new();
                let mut cur_cx: Option<f32> = None;
                let mut cur_fx: Option<f32> = None;
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        8 => layer = pairs[i].1.to_string(),
                        70 => flags = pairs[i].1.parse().unwrap_or(0),
                        71 => degree = pairs[i].1.parse().unwrap_or(3),
                        40 => {
                            if let Ok(k) = pairs[i].1.parse::<f32>() {
                                knots.push(k);
                            }
                        }
                        10 => cur_cx = pairs[i].1.parse::<f32>().ok(),
                        20 => {
                            if let (Some(x), Ok(y)) = (cur_cx.take(), pairs[i].1.parse::<f32>()) {
                                ctrl_pts.push([x * unit_scale_m, y * unit_scale_m]);
                            }
                        }
                        11 => cur_fx = pairs[i].1.parse::<f32>().ok(),
                        21 => {
                            if let (Some(x), Ok(y)) = (cur_fx.take(), pairs[i].1.parse::<f32>()) {
                                fit_pts.push([x * unit_scale_m, y * unit_scale_m]);
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                if ctrl_pts.len() >= 2 || fit_pts.len() >= 2 {
                    out.push(DxfEntity::Spline {
                        layer,
                        closed: (flags & 1) != 0,
                        degree,
                        knots,
                        ctrl_pts,
                        fit_pts,
                    });
                }
            }
            "POINT" => {
                let mut layer = "4".to_string();
                let (mut x, mut y) = (0.0_f32, 0.0_f32);
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        8 => layer = pairs[i].1.to_string(),
                        10 => x = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        20 => y = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        _ => {}
                    }
                    i += 1;
                }
                out.push(DxfEntity::Point { layer, pos: [x, y] });
            }
            "TEXT" | "MTEXT" => {
                let (mut x, mut y) = (0.0_f32, 0.0_f32);
                let mut txt = String::new();
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        10 => x = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        20 => y = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        1 => txt = pairs[i].1.to_string(),
                        _ => {}
                    }
                    i += 1;
                }
                if !txt.is_empty() {
                    out.push(DxfEntity::Text {
                        pos: [x, y],
                        text: txt,
                    });
                }
            }
            "INSERT" => {
                let mut block_name = String::new();
                let (mut tx, mut ty) = (0.0_f32, 0.0_f32);
                let (mut sx, mut sy) = (1.0_f32, 1.0_f32);
                let mut rot_deg = 0.0_f32;
                i += 1;
                while i < end && pairs[i].0 != 0 {
                    match pairs[i].0 {
                        2 => block_name = pairs[i].1.to_string(),
                        10 => tx = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        20 => ty = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                        41 => sx = pairs[i].1.parse().unwrap_or(1.0),
                        42 => sy = pairs[i].1.parse().unwrap_or(1.0),
                        50 => rot_deg = pairs[i].1.parse().unwrap_or(0.0),
                        _ => {}
                    }
                    i += 1;
                }
                if !block_name.is_empty() {
                    out.push(DxfEntity::Insert {
                        block_name,
                        tx,
                        ty,
                        sx,
                        sy,
                        rot_deg,
                    });
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    out
}

fn expand_insert(
    block_name: &str,
    mut tf: InsertTransform,
    blocks: &HashMap<String, DxfBlock>,
    depth: usize,
) -> Vec<DxfEntity> {
    if depth > 4 {
        return Vec::new();
    }
    let Some(blk) = blocks.get(block_name) else {
        return Vec::new();
    };
    tf.base = blk.base_pt;
    let mut resolved = Vec::with_capacity(blk.entities.len());
    for ent in &blk.entities {
        let te = transform_entity(ent, &tf);
        if let DxfEntity::Insert {
            block_name: sub_name,
            tx: stx,
            ty: sty,
            sx: ssx,
            sy: ssy,
            rot_deg: srot,
        } = te
        {
            let sub_tf = InsertTransform {
                base: [0.0, 0.0],
                tx: stx,
                ty: sty,
                sx: ssx,
                sy: ssy,
                rot_rad: srot.to_radians(),
            };
            resolved.extend(expand_insert(&sub_name, sub_tf, blocks, depth + 1));
        } else {
            resolved.push(te);
        }
    }
    resolved
}

#[derive(Debug, Clone)]
struct ParsedSegment {
    p0: [f32; 2],
    p1: [f32; 2],
    kind: CurveSegmentKind,
    sampled_pts: Option<Vec<[f32; 2]>>,
}

impl ParsedSegment {
    fn reversed(self) -> Self {
        let kind = match self.kind {
            CurveSegmentKind::Line => CurveSegmentKind::Line,
            CurveSegmentKind::Arc { bulge } => CurveSegmentKind::Arc { bulge: -bulge },
            CurveSegmentKind::QuadraticBezier { ctrl } => CurveSegmentKind::QuadraticBezier { ctrl },
            CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => CurveSegmentKind::CubicBezier {
                ctrl1: ctrl2,
                ctrl2: ctrl1,
            },
        };
        let sampled_pts = self.sampled_pts.map(|mut pts| {
            pts.reverse();
            pts
        });
        Self {
            p0: self.p1,
            p1: self.p0,
            kind,
            sampled_pts,
        }
    }

    fn tessellate(&self) -> Vec<[f32; 2]> {
        if let Some(pts) = &self.sampled_pts {
            return pts.clone();
        }
        match self.kind {
            CurveSegmentKind::Line => vec![self.p0, self.p1],
            CurveSegmentKind::Arc { bulge } => tessellate_arc_bulge(self.p0, self.p1, bulge),
            CurveSegmentKind::QuadraticBezier { ctrl } => {
                tessellate_quad_bezier(self.p0, ctrl, self.p1, 16)
            }
            CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
                tessellate_cubic_bezier(self.p0, ctrl1, ctrl2, self.p1, 20)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedLoop {
    points: Vec<[f32; 2]>,
    edge_ranges: Vec<Vec<usize>>,
    anchors: Vec<AnchorPoint2D>,
    curve_edges: Vec<CurveEdge>,
}

fn build_parsed_loop_from_segments(mut segs: Vec<ParsedSegment>) -> Option<ParsedLoop> {
    if segs.is_empty() {
        return None;
    }
    let has_curve = segs
        .iter()
        .any(|s| !matches!(s.kind, CurveSegmentKind::Line) || s.sampled_pts.is_some());

    // Helper to tessellate current segment list
    let tessellate_all = |segments: &[ParsedSegment]| -> (Vec<[f32; 2]>, Vec<Vec<usize>>) {
        let mut pts: Vec<[f32; 2]> = Vec::new();
        let mut starts: Vec<usize> = Vec::with_capacity(segments.len());
        for seg in segments {
            starts.push(pts.len());
            let sp = seg.tessellate();
            if sp.len() >= 2 {
                pts.extend_from_slice(&sp[..sp.len() - 1]);
            } else if !sp.is_empty() {
                pts.push(sp[0]);
            }
        }
        let total = pts.len();
        let mut ranges = Vec::with_capacity(segments.len());
        if total >= 3 {
            for k in 0..segments.len() {
                let s = starts[k];
                let e = if k + 1 < segments.len() {
                    starts[k + 1]
                } else {
                    total
                };
                let mut idxs: Vec<usize> = (s..e).collect();
                idxs.push(e % total);
                ranges.push(idxs);
            }
        }
        (pts, ranges)
    };

    let (mut pts, mut ranges) = tessellate_all(&segs);
    if pts.len() < 3 {
        return None;
    }
    if signed_area_2d(&pts) < 0.0 {
        segs.reverse();
        segs = segs.into_iter().map(ParsedSegment::reversed).collect();
        let (r_pts, r_ranges) = tessellate_all(&segs);
        pts = r_pts;
        ranges = r_ranges;
    }

    if !has_curve {
        // Plain polygon: clean degenerate consecutive duplicates via clean_loop_ccw
        let cl = clean_loop_ccw(&pts);
        if cl.len() < 3 {
            return None;
        }
        let m = cl.len();
        let simple_ranges = (0..m).map(|k| vec![k, (k + 1) % m]).collect();
        return Some(ParsedLoop {
            points: cl,
            edge_ranges: simple_ranges,
            anchors: Vec::new(),
            curve_edges: Vec::new(),
        });
    }

    let m = segs.len();
    let anchors: Vec<AnchorPoint2D> = segs
        .iter()
        .enumerate()
        .map(|(k, s)| AnchorPoint2D {
            id: format!("a_{k}"),
            pos: s.p0,
            corner: true,
        })
        .collect();
    let curve_edges: Vec<CurveEdge> = segs
        .iter()
        .enumerate()
        .map(|(k, s)| CurveEdge {
            id: format!("edge_{k}"),
            name: format!("edge_{k}"),
            start_anchor: format!("a_{k}"),
            end_anchor: format!("a_{}", (k + 1) % m),
            curve: s.kind.clone(),
            seam_allowance_mm: 0.0,
        })
        .collect();

    Some(ParsedLoop {
        points: pts,
        edge_ranges: ranges,
        anchors,
        curve_edges,
    })
}

fn spline_to_segments(
    degree: usize,
    knots: &[f32],
    ctrl_pts: &[[f32; 2]],
    fit_pts: &[[f32; 2]],
) -> Vec<ParsedSegment> {
    if degree == 3 && ctrl_pts.len() == 4 {
        return vec![ParsedSegment {
            p0: ctrl_pts[0],
            p1: ctrl_pts[3],
            kind: CurveSegmentKind::CubicBezier {
                ctrl1: ctrl_pts[1],
                ctrl2: ctrl_pts[2],
            },
            sampled_pts: None,
        }];
    }
    if degree == 2 && ctrl_pts.len() == 3 {
        return vec![ParsedSegment {
            p0: ctrl_pts[0],
            p1: ctrl_pts[2],
            kind: CurveSegmentKind::QuadraticBezier { ctrl: ctrl_pts[1] },
            sampled_pts: None,
        }];
    }
    if ctrl_pts.len() >= 2 {
        let sampled = tessellate_bspline(degree.max(1), knots, ctrl_pts, (ctrl_pts.len() * 6).clamp(12, 64));
        if sampled.len() >= 2 {
            let p0 = sampled[0];
            let p1 = *sampled.last().unwrap();
            // Approximate overall curve handle via Hermite/Catmull-Rom chord tangents for B-Rep metadata
            let q1 = sampled[sampled.len() / 3];
            let q2 = sampled[(2 * sampled.len()) / 3];
            let kind = if degree <= 2 {
                CurveSegmentKind::QuadraticBezier {
                    ctrl: sampled[sampled.len() / 2],
                }
            } else {
                CurveSegmentKind::CubicBezier {
                    ctrl1: q1,
                    ctrl2: q2,
                }
            };
            return vec![ParsedSegment {
                p0,
                p1,
                kind,
                sampled_pts: Some(sampled),
            }];
        }
    }
    if fit_pts.len() >= 2 {
        let mut segs = Vec::with_capacity(fit_pts.len() - 1);
        for w in fit_pts.windows(2) {
            segs.push(ParsedSegment {
                p0: w[0],
                p1: w[1],
                kind: CurveSegmentKind::Line,
                sampled_pts: None,
            });
        }
        return segs;
    }
    Vec::new()
}

/// Stitch unordered open boundary segments (`LINE`, `ARC`, `SPLINE`, open `LWPOLYLINE`) into closed loops.
fn stitch_segments_into_loops(mut pool: Vec<ParsedSegment>) -> Vec<ParsedLoop> {
    let mut loops = Vec::new();
    let tol = 2e-3_f32; // 2 mm endpoint stitching tolerance

    while !pool.is_empty() {
        let first = pool.remove(0);
        let mut chain = vec![first];

        loop {
            let head = chain[0].p0;
            let tail = chain.last().unwrap().p1;
            if chain.len() >= 2 && dist_2d(head, tail) <= tol {
                break;
            }
            // Find closest segment connecting to `tail`
            let mut best_idx: Option<(usize, bool, f32)> = None;
            for (idx, seg) in pool.iter().enumerate() {
                let d_fwd = dist_2d(tail, seg.p0);
                let d_rev = dist_2d(tail, seg.p1);
                if d_fwd <= tol && best_idx.map(|b| d_fwd < b.2).unwrap_or(true) {
                    best_idx = Some((idx, false, d_fwd));
                }
                if d_rev <= tol && best_idx.map(|b| d_rev < b.2).unwrap_or(true) {
                    best_idx = Some((idx, true, d_rev));
                }
            }
            if let Some((idx, rev, _)) = best_idx {
                let seg = pool.remove(idx);
                chain.push(if rev { seg.reversed() } else { seg });
            } else {
                break;
            }
        }

        let head = chain[0].p0;
        let tail = chain.last().unwrap().p1;
        if dist_2d(head, tail) <= tol * 2.5
            && let Some(pl) = build_parsed_loop_from_segments(chain)
        {
            loops.push(pl);
        }
    }
    loops
}

fn entity_to_polyline_points(ent: &DxfEntity) -> Vec<[f32; 2]> {
    match ent {
        DxfEntity::LwPolyline { closed, verts, .. } => {
            if verts.len() < 2 {
                return Vec::new();
            }
            let n = verts.len();
            let segs = if *closed { n } else { n - 1 };
            let mut pts = Vec::new();
            for k in 0..segs {
                let (p0, b) = verts[k];
                let (p1, _) = verts[(k + 1) % n];
                let sp = tessellate_arc_bulge(p0, p1, b);
                if k > 0 && !sp.is_empty() {
                    pts.extend_from_slice(&sp[1..]);
                } else {
                    pts.extend_from_slice(&sp);
                }
            }
            pts
        }
        DxfEntity::Line { p0, p1, .. } => vec![*p0, *p1],
        DxfEntity::Arc {
            center,
            radius,
            start_deg,
            end_deg,
            ..
        } => {
            let sweep = arc_sweep_deg(*start_deg, *end_deg);
            let a0 = start_deg.to_radians();
            let a1 = (start_deg + sweep).to_radians();
            let p0 = [center[0] + radius * a0.cos(), center[1] + radius * a0.sin()];
            let p1 = [center[0] + radius * a1.cos(), center[1] + radius * a1.sin()];
            let bulge = (sweep.to_radians() * 0.25).tan();
            tessellate_arc_bulge(p0, p1, bulge)
        }
        DxfEntity::Spline {
            degree,
            knots,
            ctrl_pts,
            fit_pts,
            ..
        } => {
            let segs = spline_to_segments(*degree, knots, ctrl_pts, fit_pts);
            let mut pts = Vec::new();
            for (k, s) in segs.iter().enumerate() {
                let sp = s.tessellate();
                if k > 0 && !sp.is_empty() {
                    pts.extend_from_slice(&sp[1..]);
                } else {
                    pts.extend_from_slice(&sp);
                }
            }
            pts
        }
        _ => Vec::new(),
    }
}

#[derive(Debug, Clone)]
enum RawNotch {
    Line([f32; 2], [f32; 2]),
    Point([f32; 2]),
}

fn poly_centroid(pts: &[[f32; 2]]) -> [f32; 2] {
    if pts.is_empty() {
        return [0.0, 0.0];
    }
    let inv = 1.0 / pts.len() as f32;
    let sx: f32 = pts.iter().map(|p| p[0]).sum();
    let sy: f32 = pts.iter().map(|p| p[1]).sum();
    [sx * inv, sy * inv]
}

fn min_dist_to_loop(p: [f32; 2], poly: &[[f32; 2]]) -> f32 {
    let n = poly.len();
    if n < 2 {
        return f32::INFINITY;
    }
    let mut best = f32::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 1e-12 {
            (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = dist_2d(p, [a[0] + t * dx, a[1] + t * dy]);
        if d < best {
            best = d;
        }
    }
    best
}

fn reconstruct_notches_for_panel(
    raw_notches: &[RawNotch],
    outer_norm: &[[f32; 2]],
    named_edges: &[NamedEdge],
    shift: impl Fn([f32; 2]) -> [f32; 2],
) -> Vec<NotchSpec> {
    // Collect projected hits: (edge_name, u, depth_mm, edge_len_m)
    let mut hits: Vec<(String, f32, f32, f32)> = Vec::new();
    for rn in raw_notches {
        let (anchor_pt, depth_mm) = match *rn {
            RawNotch::Line(p0, p1) => {
                let s0 = shift(p0);
                let s1 = shift(p1);
                let d0 = min_dist_to_loop(s0, outer_norm);
                let d1 = min_dist_to_loop(s1, outer_norm);
                let depth = (dist_2d(s0, s1) * 1000.0).max(0.5);
                if d0 <= d1 { (s0, depth) } else { (s1, depth) }
            }
            RawNotch::Point(pos) => (shift(pos), 4.0),
        };

        let mut best: Option<(String, f32, f32, f32)> = None;
        for ne in named_edges {
            let epts: Vec<[f32; 2]> = ne
                .vertex_indices
                .iter()
                .filter_map(|&vi| outer_norm.get(vi).copied())
                .collect();
            if epts.len() < 2 {
                continue;
            }
            let (d, u, len_m) = project_point_onto_polyline(anchor_pt, &epts);
            if best.as_ref().map(|b| d < b.3).unwrap_or(true) {
                best = Some((ne.name.clone(), u, len_m, d));
            }
        }
        if let Some((ename, u, len_m, dist_m)) = best
            && dist_m <= 0.05
        {
            hits.push((ename, u, depth_mm, len_m));
        }
    }

    // Group by edge name and cluster ticks within <= 5 mm into double/triple notches
    hits.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut notches = Vec::new();
    let mut i = 0usize;
    let mut n_idx = 0usize;
    while i < hits.len() {
        let edge_name = hits[i].0.clone();
        let edge_len = hits[i].3.max(1e-6);
        let mut sum_u = hits[i].1;
        let mut sum_depth = hits[i].2;
        let mut count = 1usize;
        let mut last_u = hits[i].1;
        i += 1;
        while i < hits.len()
            && hits[i].0 == edge_name
            && (hits[i].1 - last_u) * edge_len <= 0.005
        {
            last_u = hits[i].1;
            sum_u += hits[i].1;
            sum_depth += hits[i].2;
            count += 1;
            i += 1;
        }
        notches.push(NotchSpec {
            id: format!("notch_{n_idx}"),
            edge: edge_name,
            u: (sum_u / count as f32).clamp(0.0, 1.0),
            depth_mm: (sum_depth / count as f32).max(0.5),
            width_mm: 3.0,
            count: count.min(255) as u8,
            shape: NotchShape::Slit,
        });
        n_idx += 1;
    }
    notches
}

fn build_panels_from_entities(
    entities: &[DxfEntity],
    default_id: Option<&str>,
    single_block_scope: bool,
    default_fabric: &str,
    pd_mm: f32,
    id_counter: &mut usize,
) -> Vec<PanelSpecV2> {
    let mut cut_loops: Vec<ParsedLoop> = Vec::new();
    let mut sew_loops: Vec<ParsedLoop> = Vec::new();
    let mut cut_open_segs: Vec<ParsedSegment> = Vec::new();
    let mut sew_open_segs: Vec<ParsedSegment> = Vec::new();
    let mut hole_loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut hole_open_segs: Vec<ParsedSegment> = Vec::new();
    let mut internal_polylines: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut grain_lines: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut raw_notches: Vec<RawNotch> = Vec::new();
    let mut text_labels: Vec<([f32; 2], String)> = Vec::new();

    for ent in entities {
        match ent {
            DxfEntity::LwPolyline {
                layer,
                closed,
                verts,
            } => {
                let lay = layer.trim().to_ascii_uppercase();
                match lay.as_str() {
                    "1" | "CUT" | "14" | "SEW" | "SEAM" | "11" | "INTCUT" => {
                        let is_sew = matches!(lay.as_str(), "14" | "SEW" | "SEAM");
                        let is_hole = matches!(lay.as_str(), "11" | "INTCUT");
                        let mut segs = Vec::new();
                        let n = verts.len();
                        let count = if *closed { n } else { n.saturating_sub(1) };
                        for k in 0..count {
                            let (p0, bulge) = verts[k];
                            let (p1, _) = verts[(k + 1) % n];
                            if dist_2d(p0, p1) < 1e-7 {
                                continue;
                            }
                            let kind = if bulge.is_finite() && bulge.abs() > 1e-6 {
                                CurveSegmentKind::Arc { bulge }
                            } else {
                                CurveSegmentKind::Line
                            };
                            segs.push(ParsedSegment {
                                p0,
                                p1,
                                kind,
                                sampled_pts: None,
                            });
                        }
                        if *closed {
                            if let Some(pl) = build_parsed_loop_from_segments(segs) {
                                if is_hole {
                                    let mut hl = pl.points;
                                    hl.reverse(); // CW hole
                                    hole_loops.push(hl);
                                } else if is_sew {
                                    sew_loops.push(pl);
                                } else {
                                    cut_loops.push(pl);
                                }
                            }
                        } else if is_hole {
                            hole_open_segs.extend(segs);
                        } else if is_sew {
                            sew_open_segs.extend(segs);
                        } else {
                            cut_open_segs.extend(segs);
                        }
                    }
                    "8" | "INT" => {
                        let pts = entity_to_polyline_points(ent);
                        if pts.len() >= 2 {
                            internal_polylines.push(pts);
                        }
                    }
                    "4" | "NOTCH" if verts.len() >= 2 => {
                        raw_notches.push(RawNotch::Line(verts[0].0, verts.last().unwrap().0));
                    }
                    _ => {}
                }
            }
            DxfEntity::Line { layer, p0, p1 } => {
                let lay = layer.trim().to_ascii_uppercase();
                match lay.as_str() {
                    "1" | "CUT" => {
                        if dist_2d(*p0, *p1) > 1e-7 {
                            cut_open_segs.push(ParsedSegment {
                                p0: *p0,
                                p1: *p1,
                                kind: CurveSegmentKind::Line,
                                sampled_pts: None,
                            });
                        }
                    }
                    "14" | "SEW" | "SEAM" => {
                        if dist_2d(*p0, *p1) > 1e-7 {
                            sew_open_segs.push(ParsedSegment {
                                p0: *p0,
                                p1: *p1,
                                kind: CurveSegmentKind::Line,
                                sampled_pts: None,
                            });
                        }
                    }
                    "11" | "INTCUT" => {
                        if dist_2d(*p0, *p1) > 1e-7 {
                            hole_open_segs.push(ParsedSegment {
                                p0: *p0,
                                p1: *p1,
                                kind: CurveSegmentKind::Line,
                                sampled_pts: None,
                            });
                        }
                    }
                    "4" | "NOTCH" => raw_notches.push(RawNotch::Line(*p0, *p1)),
                    "7" | "GRAIN" => grain_lines.push((*p0, *p1)),
                    "8" | "INT" => internal_polylines.push(vec![*p0, *p1]),
                    _ => {}
                }
            }
            DxfEntity::Arc {
                layer,
                center,
                radius,
                start_deg,
                end_deg,
            } => {
                let lay = layer.trim().to_ascii_uppercase();
                let sweep = arc_sweep_deg(*start_deg, *end_deg);
                let a0 = start_deg.to_radians();
                let a1 = (start_deg + sweep).to_radians();
                let p0 = [center[0] + radius * a0.cos(), center[1] + radius * a0.sin()];
                let p1 = [center[0] + radius * a1.cos(), center[1] + radius * a1.sin()];
                let bulge = (sweep.to_radians() * 0.25).tan();
                let seg = ParsedSegment {
                    p0,
                    p1,
                    kind: CurveSegmentKind::Arc { bulge },
                    sampled_pts: None,
                };
                match lay.as_str() {
                    "1" | "CUT" => cut_open_segs.push(seg),
                    "14" | "SEW" | "SEAM" => sew_open_segs.push(seg),
                    "11" | "INTCUT" => hole_open_segs.push(seg),
                    "8" | "INT" => {
                        let pts = seg.tessellate();
                        if pts.len() >= 2 {
                            internal_polylines.push(pts);
                        }
                    }
                    _ => {}
                }
            }
            DxfEntity::Spline {
                layer,
                closed,
                degree,
                knots,
                ctrl_pts,
                fit_pts,
            } => {
                let lay = layer.trim().to_ascii_uppercase();
                let segs = spline_to_segments(*degree, knots, ctrl_pts, fit_pts);
                match lay.as_str() {
                    "1" | "CUT" => {
                        if *closed {
                            if let Some(pl) = build_parsed_loop_from_segments(segs) {
                                cut_loops.push(pl);
                            }
                        } else {
                            cut_open_segs.extend(segs);
                        }
                    }
                    "14" | "SEW" | "SEAM" => {
                        if *closed {
                            if let Some(pl) = build_parsed_loop_from_segments(segs) {
                                sew_loops.push(pl);
                            }
                        } else {
                            sew_open_segs.extend(segs);
                        }
                    }
                    "11" | "INTCUT" => {
                        if *closed {
                            if let Some(pl) = build_parsed_loop_from_segments(segs) {
                                let mut hl = pl.points;
                                hl.reverse();
                                hole_loops.push(hl);
                            }
                        } else {
                            hole_open_segs.extend(segs);
                        }
                    }
                    "8" | "INT" => {
                        let pts = entity_to_polyline_points(ent);
                        if pts.len() >= 2 {
                            internal_polylines.push(pts);
                        }
                    }
                    _ => {}
                }
            }
            DxfEntity::Point { layer, pos } => {
                let lay = layer.trim().to_ascii_uppercase();
                if lay == "4" || lay == "NOTCH" {
                    raw_notches.push(RawNotch::Point(*pos));
                }
            }
            DxfEntity::Text { pos, text } => {
                text_labels.push((*pos, text.clone()));
            }
            DxfEntity::Insert { .. } => {}
        }
    }

    // Stitch open boundary segments into closed loops
    cut_loops.extend(stitch_segments_into_loops(cut_open_segs));
    sew_loops.extend(stitch_segments_into_loops(sew_open_segs));
    for hl_pl in stitch_segments_into_loops(hole_open_segs) {
        let mut hl = hl_pl.points;
        hl.reverse();
        hole_loops.push(hl);
    }

    // Pair Layer 14 (Sew Line) with enclosing Layer 1 (Cut Line)
    // Each entry is (primary_outer_sew_loop, optional_cut_loop_points)
    let mut paired_boundaries: Vec<(ParsedLoop, Vec<[f32; 2]>)> = Vec::new();
    let mut used_cut: Vec<bool> = vec![false; cut_loops.len()];

    for sew in sew_loops {
        let c = poly_centroid(&sew.points);
        let mut matched_cut_idx: Option<usize> = None;
        for (ci, cut) in cut_loops.iter().enumerate() {
            if !used_cut[ci] && point_in_poly_2d(c, &cut.points) {
                matched_cut_idx = Some(ci);
                break;
            }
        }
        if matched_cut_idx.is_none() && single_block_scope && cut_loops.len() == 1 && !used_cut[0] {
            matched_cut_idx = Some(0);
        }
        if let Some(ci) = matched_cut_idx {
            used_cut[ci] = true;
            paired_boundaries.push((sew, cut_loops[ci].points.clone()));
        } else {
            paired_boundaries.push((sew, Vec::new()));
        }
    }
    for (ci, cut) in cut_loops.into_iter().enumerate() {
        if !used_cut[ci] {
            paired_boundaries.push((cut, Vec::new()));
        }
    }

    let single_panel_in_block = single_block_scope && paired_boundaries.len() == 1;
    let mut panels = Vec::with_capacity(paired_boundaries.len());

    for (outer_pl, cut_pts_raw) in paired_boundaries {
        let outer = outer_pl.points;
        let enclosure = if cut_pts_raw.len() >= 3 {
            &cut_pts_raw
        } else {
            &outer
        };

        // Assign panel ID from Layer 19 TEXT (falling back to block name or counter)
        let mut id = default_id
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().replace(' ', "_"))
            .unwrap_or_else(|| format!("dxf_panel_{}", *id_counter));
        *id_counter += 1;

        for (pt, txt) in &text_labels {
            if single_panel_in_block || point_in_poly_2d(*pt, enclosure) {
                let cleaned = txt
                    .strip_prefix("Piece Name:")
                    .unwrap_or(txt)
                    .trim()
                    .replace(' ', "_");
                if !cleaned.is_empty() {
                    id = cleaned;
                    break;
                }
            }
        }

        // Assign grainline angle
        let mut grain_deg = 0.0_f32;
        for &(g0, g1) in &grain_lines {
            let mid = [0.5 * (g0[0] + g1[0]), 0.5 * (g0[1] + g1[1])];
            if single_panel_in_block || point_in_poly_2d(mid, enclosure) {
                let ang = (g1[1] - g0[1]).atan2(g1[0] - g0[0]).to_degrees() - 90.0;
                grain_deg = ((ang + 180.0).rem_euclid(360.0)) - 180.0;
                break;
            }
        }

        // Assign interior holes & internal lines
        let holes: Vec<Vec<[f32; 2]>> = hole_loops
            .iter()
            .filter(|h| !h.is_empty() && (single_panel_in_block || point_in_poly_2d(h[0], enclosure)))
            .cloned()
            .collect();
        let internal_lines: Vec<InternalLine> = internal_polylines
            .iter()
            .enumerate()
            .filter(|(_, il)| {
                !il.is_empty()
                    && (single_panel_in_block
                        || point_in_poly_2d(il[0], enclosure)
                        || point_in_poly_2d(poly_centroid(il), enclosure))
            })
            .map(|(li, il)| InternalLine {
                id: format!("dxf_internal_{li}"),
                points_2d: il.clone(),
                fold_angle_deg: None,
                fold_strength: 0.0,
            })
            .collect();

        // Filter notches belonging to this panel
        let panel_notches_raw: Vec<RawNotch> = if single_panel_in_block {
            raw_notches.clone()
        } else {
            raw_notches
                .iter()
                .filter(|rn| match *rn {
                    RawNotch::Line(p0, p1) => {
                        let d = min_dist_to_loop(*p0, &outer).min(min_dist_to_loop(*p1, &outer));
                        d <= 0.05
                    }
                    RawNotch::Point(pos) => min_dist_to_loop(*pos, &outer) <= 0.05,
                })
                .cloned()
                .collect()
        };

        // Normalize panel local UV origin to (0, 0) based on Sew Line (`outer_loop`)
        let min_x = outer.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let min_y = outer.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let shift = |p: [f32; 2]| -> [f32; 2] { [p[0] - min_x, p[1] - min_y] };

        let outer_norm: Vec<[f32; 2]> = outer.into_iter().map(shift).collect();
        let cut_norm: Vec<[f32; 2]> = cut_pts_raw.into_iter().map(shift).collect();
        let holes_norm: Vec<Vec<[f32; 2]>> = holes
            .into_iter()
            .map(|h| h.into_iter().map(shift).collect())
            .collect();
        let lines_norm: Vec<InternalLine> = internal_lines
            .into_iter()
            .map(|mut il| {
                il.points_2d = il.points_2d.into_iter().map(shift).collect();
                il
            })
            .collect();

        let anchors_norm: Vec<AnchorPoint2D> = outer_pl
            .anchors
            .into_iter()
            .map(|mut a| {
                a.pos = shift(a.pos);
                a
            })
            .collect();
        let curve_edges_norm: Vec<CurveEdge> = outer_pl
            .curve_edges
            .into_iter()
            .map(|mut ce| {
                ce.curve = match ce.curve {
                    CurveSegmentKind::Line => CurveSegmentKind::Line,
                    CurveSegmentKind::Arc { bulge } => CurveSegmentKind::Arc { bulge },
                    CurveSegmentKind::QuadraticBezier { ctrl } => {
                        CurveSegmentKind::QuadraticBezier { ctrl: shift(ctrl) }
                    }
                    CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
                        CurveSegmentKind::CubicBezier {
                            ctrl1: shift(ctrl1),
                            ctrl2: shift(ctrl2),
                        }
                    }
                };
                ce
            })
            .collect();

        let named_edges: Vec<NamedEdge> = outer_pl
            .edge_ranges
            .into_iter()
            .enumerate()
            .map(|(k, vertex_indices)| NamedEdge {
                name: format!("edge_{k}"),
                vertex_indices,
            })
            .collect();

        let notches = reconstruct_notches_for_panel(&panel_notches_raw, &outer_norm, &named_edges, shift);

        panels.push(PanelSpecV2 {
            id,
            fabric: default_fabric.into(),
            layer: 0,
            grain_deg,
            particle_distance_mm: pd_mm,
            mesh_mode: MeshMode::Tri,
            outer_loop: outer_norm,
            named_edges,
            holes: holes_norm,
            internal_lines: lines_norm,
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
            anchors: anchors_norm,
            curve_edges: curve_edges_norm,
            notches,
            cut_loop: cut_norm,
            ..Default::default()
        });
    }

    panels
}

/// Import panels from an AAMA / ASTM D6673 ASCII `.dxf` string back into `Vec<PanelSpecV2>`.
///
/// Supports both `SECTION / BLOCKS` + `INSERT` panel instancing and flat `ENTITIES`-only DXF files,
/// `ARC`, `LWPOLYLINE` / `POLYLINE` bulge (`42`), `SPLINE` curves, Layer `4` notches, and
/// distinct Layer `1` (Cut Line) vs. Layer `14` (Sew Line) boundaries.
pub fn import_panels_from_aama_dxf(
    dxf_text: &str,
    default_fabric: &str,
    pd_mm: f32,
) -> Result<Vec<PanelSpecV2>, PatternError> {
    let lines: Vec<&str> = dxf_text.lines().map(str::trim).collect();
    if lines.len() < 4 {
        return Err(PatternError::CadParse("DXF content too short".into()));
    }

    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut idx = 0usize;
    while idx + 1 < lines.len() {
        if let Ok(code) = lines[idx].parse::<i32>() {
            pairs.push((code, lines[idx + 1]));
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let mut unit_scale_m = 0.001_f32; // default mm -> m (ASTM D6673)
    for w in pairs.windows(2) {
        if w[0].0 == 9 && w[0].1 == "$INSUNITS" && w[1].0 == 70 {
            unit_scale_m = match w[1].1 {
                "1" => 0.0254, // inches
                "4" => 0.001,  // mm
                "5" => 0.01,   // cm
                "6" => 1.0,    // m
                _ => 0.001,
            };
        }
    }

    // Locate SECTION boundaries (BLOCKS and ENTITIES)
    let mut blocks: HashMap<String, DxfBlock> = HashMap::new();
    let mut entities_ranges: Vec<(usize, usize)> = Vec::new();
    let mut saw_any_section = false;

    let mut i = 0usize;
    while i < pairs.len() {
        if pairs[i].0 == 0 && pairs[i].1 == "SECTION" && i + 1 < pairs.len() && pairs[i + 1].0 == 2
        {
            saw_any_section = true;
            let sec_name = pairs[i + 1].1;
            let sec_start = i + 2;
            let mut sec_end = sec_start;
            while sec_end < pairs.len() && !(pairs[sec_end].0 == 0 && pairs[sec_end].1 == "ENDSEC")
            {
                sec_end += 1;
            }
            if sec_name == "BLOCKS" {
                let mut bi = sec_start;
                while bi < sec_end {
                    if pairs[bi].0 == 0 && pairs[bi].1 == "BLOCK" {
                        let mut bname = String::new();
                        let (mut bx, mut by) = (0.0_f32, 0.0_f32);
                        bi += 1;
                        while bi < sec_end && pairs[bi].0 != 0 {
                            match pairs[bi].0 {
                                2 => bname = pairs[bi].1.to_string(),
                                10 => bx = pairs[bi].1.parse().unwrap_or(0.0) * unit_scale_m,
                                20 => by = pairs[bi].1.parse().unwrap_or(0.0) * unit_scale_m,
                                _ => {}
                            }
                            bi += 1;
                        }
                        let body_start = bi;
                        while bi < sec_end && !(pairs[bi].0 == 0 && pairs[bi].1 == "ENDBLK") {
                            bi += 1;
                        }
                        let body_end = bi;
                        if !bname.is_empty() {
                            let ents =
                                parse_entities_slice(&pairs, body_start, body_end, unit_scale_m);
                            blocks.insert(
                                bname,
                                DxfBlock {
                                    base_pt: [bx, by],
                                    entities: ents,
                                },
                            );
                        }
                        // Skip ENDBLK header pairs
                        if bi < sec_end {
                            bi += 1;
                            while bi < sec_end && pairs[bi].0 != 0 {
                                bi += 1;
                            }
                        }
                    } else {
                        bi += 1;
                    }
                }
            } else if sec_name == "ENTITIES" {
                entities_ranges.push((sec_start, sec_end));
            }
            i = (sec_end + 1).min(pairs.len());
        } else {
            i += 1;
        }
    }

    let mut top_entities: Vec<DxfEntity> = Vec::new();
    if saw_any_section {
        for (s, e) in entities_ranges {
            top_entities.extend(parse_entities_slice(&pairs, s, e, unit_scale_m));
        }
    } else {
        top_entities.extend(parse_entities_slice(&pairs, 0, pairs.len(), unit_scale_m));
    }

    let mut panels: Vec<PanelSpecV2> = Vec::new();
    let mut loose_entities: Vec<DxfEntity> = Vec::new();
    let mut id_counter = 0usize;

    for ent in top_entities {
        if let DxfEntity::Insert {
            block_name,
            tx,
            ty,
            sx,
            sy,
            rot_deg,
        } = ent
        {
            let tf = InsertTransform {
                base: [0.0, 0.0],
                tx,
                ty,
                sx,
                sy,
                rot_rad: rot_deg.to_radians(),
            };
            let expanded = expand_insert(&block_name, tf, &blocks, 0);
            if !expanded.is_empty() {
                let mut block_panels = build_panels_from_entities(
                    &expanded,
                    Some(&block_name),
                    true,
                    default_fabric,
                    pd_mm,
                    &mut id_counter,
                );
                panels.append(&mut block_panels);
            }
        } else {
            loose_entities.push(ent);
        }
    }

    if !loose_entities.is_empty() {
        let mut flat_panels = build_panels_from_entities(
            &loose_entities,
            None,
            false,
            default_fabric,
            pd_mm,
            &mut id_counter,
        );
        panels.append(&mut flat_panels);
    }

    if panels.is_empty() {
        return Err(PatternError::CadParse(
            "no closed layer-1 or layer-14 boundary polylines found in DXF".into(),
        ));
    }

    Ok(panels)
}

// ============================================================================
// ASTM D6673 `.rul` Grading Rule Table Export & Import
// ============================================================================

/// Export a `GradingTableSpec` to an ASTM D6673 compliant `.rul` grading rule table string.
pub fn export_grading_rul(panel_id: &str, table: &GradingTableSpec) -> String {
    let mut out = String::with_capacity(256 + table.rules.len() * 48);
    let _ = writeln!(out, "AUTHOR: MRelay Garment Core");
    let _ = writeln!(out, "VERSION: ASTM D6673");
    let _ = writeln!(out, "PIECE: {panel_id}");
    let _ = writeln!(out, "UNITS: METRIC");
    let _ = writeln!(out, "NUMBER OF SIZES: {}", table.sizes.len());
    let _ = writeln!(out, "SIZE LIST: {}", table.sizes.join(" "));
    let _ = writeln!(out, "SAMPLE SIZE: {}", table.base_size);
    for rule in &table.rules {
        let _ = writeln!(out, "RULE: {}", rule.anchor_or_vertex);
        let _ = writeln!(out, "DELTA {:.4} {:.4}", rule.dx_mm_per_size, rule.dy_mm_per_size);
    }
    out
}

fn parse_delta_pair(s: &str) -> Result<(f32, f32), PatternError> {
    let cleaned = s.replace(',', " ");
    let nums: Vec<&str> = cleaned.split_whitespace().collect();
    if nums.len() < 2 {
        return Err(PatternError::CadParse(format!(
            "expected two numeric values after DELTA, got '{s}'"
        )));
    }
    let dx = nums[0]
        .parse::<f32>()
        .map_err(|_| PatternError::CadParse(format!("invalid DELTA dx '{}'", nums[0])))?;
    let dy = nums[1]
        .parse::<f32>()
        .map_err(|_| PatternError::CadParse(format!("invalid DELTA dy '{}'", nums[1])))?;
    if !dx.is_finite() || !dy.is_finite() {
        return Err(PatternError::CadParse("non-finite DELTA value in .rul".into()));
    }
    Ok((dx, dy))
}

fn finalize_rul_rule(
    anchor: String,
    deltas: &[(f32, f32)],
    sizes: &[String],
    base_size: &str,
    unit_to_mm: f32,
) -> Option<PointGradeRule> {
    if deltas.is_empty() {
        return None;
    }
    let (dx, dy) = if deltas.len() == 1 {
        deltas[0]
    } else if !sizes.is_empty() && deltas.len() == sizes.len() {
        // Check if cumulative offsets relative to sample/base size (entry at base_idx == ~0)
        let base_idx = sizes.iter().position(|s| s == base_size);
        let looks_cumulative = base_idx
            .map(|bi| deltas[bi].0.abs() < 1e-4 && deltas[bi].1.abs() < 1e-4)
            .unwrap_or(false);
        if looks_cumulative && deltas.len() >= 2 {
            let denom = (deltas.len() - 1) as f32;
            let first = deltas[0];
            let last = *deltas.last().unwrap();
            ((last.0 - first.0) / denom, (last.1 - first.1) / denom)
        } else {
            let inv = 1.0 / deltas.len() as f32;
            let sx: f32 = deltas.iter().map(|d| d.0).sum();
            let sy: f32 = deltas.iter().map(|d| d.1).sum();
            (sx * inv, sy * inv)
        }
    } else {
        let inv = 1.0 / deltas.len() as f32;
        let sx: f32 = deltas.iter().map(|d| d.0).sum();
        let sy: f32 = deltas.iter().map(|d| d.1).sum();
        (sx * inv, sy * inv)
    };
    Some(PointGradeRule {
        anchor_or_vertex: anchor,
        dx_mm_per_size: dx * unit_to_mm,
        dy_mm_per_size: dy * unit_to_mm,
    })
}

/// Import an ASTM D6673 `.rul` grading rule table string into a `GradingTableSpec`.
///
/// Supports standard `.rul` headers (`AUTHOR`, `VERSION`, `UNITS`, `NUMBER OF SIZES`,
/// `SIZE LIST`, `SAMPLE SIZE`) and both multi-line (`RULE: <id>\nDELTA <dx> <dy>`) and
/// inline (`RULE: <id> / DELTA <dx> <dy>`) grading rule entries.
pub fn import_grading_rul(rul_text: &str) -> Result<GradingTableSpec, PatternError> {
    let mut unit_to_mm = 1.0_f32;
    let mut declared_num_sizes: Option<usize> = None;
    let mut sizes: Vec<String> = Vec::new();
    let mut base_size = String::new();
    let mut rules: Vec<PointGradeRule> = Vec::new();

    let mut cur_rule: Option<String> = None;
    let mut cur_deltas: Vec<(f32, f32)> = Vec::new();

    for raw_line in rul_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let upper = line.to_ascii_uppercase();

        if let Some(rest) = strip_prefix_ci(line, &upper, "UNITS:") {
            let u = rest.trim().to_ascii_uppercase();
            unit_to_mm = if u.contains("IMPERIAL") || u.contains("ENGLISH") || u.contains("INCH") {
                25.4
            } else if u == "CM" || u.contains("CENTIMETER") {
                10.0
            } else {
                1.0
            };
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "NUMBER OF SIZES:") {
            declared_num_sizes = rest.trim().parse::<usize>().ok();
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "SIZE LIST:") {
            sizes = rest
                .replace(',', " ")
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "SAMPLE SIZE:") {
            base_size = rest.trim().to_string();
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "BASE SIZE:") {
            base_size = rest.trim().to_string();
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "RULE:")
            .or_else(|| strip_prefix_ci(line, &upper, "RULE "))
        {
            if let Some(prev_anchor) = cur_rule.take()
                && let Some(r) =
                    finalize_rul_rule(prev_anchor, &cur_deltas, &sizes, &base_size, unit_to_mm)
            {
                rules.push(r);
            }
            cur_deltas.clear();

            // Support inline `RULE: <anchor> / DELTA <dx> <dy>`
            let rest_trim = rest.trim();
            if let Some(slash_idx) = rest_trim.find('/') {
                let anchor = rest_trim[..slash_idx].trim().to_string();
                let rhs = rest_trim[slash_idx + 1..].trim();
                let rhs_upper = rhs.to_ascii_uppercase();
                let delta_str = strip_prefix_ci(rhs, &rhs_upper, "DELTA:")
                    .or_else(|| strip_prefix_ci(rhs, &rhs_upper, "DELTA"))
                    .unwrap_or(rhs);
                let (dx, dy) = parse_delta_pair(delta_str.trim())?;
                cur_rule = Some(anchor);
                cur_deltas.push((dx, dy));
            } else {
                cur_rule = Some(rest_trim.to_string());
            }
        } else if let Some(rest) = strip_prefix_ci(line, &upper, "DELTA:")
            .or_else(|| strip_prefix_ci(line, &upper, "DELTA "))
        {
            if cur_rule.is_none() {
                return Err(PatternError::CadParse(
                    "encountered DELTA before RULE header in .rul".into(),
                ));
            }
            let (dx, dy) = parse_delta_pair(rest.trim())?;
            cur_deltas.push((dx, dy));
        }
    }

    if let Some(prev_anchor) = cur_rule.take()
        && let Some(r) = finalize_rul_rule(prev_anchor, &cur_deltas, &sizes, &base_size, unit_to_mm)
    {
        rules.push(r);
    }

    if sizes.is_empty()
        && let Some(n) = declared_num_sizes
        && n > 0
    {
        sizes = (0..n).map(|k| format!("size_{k}")).collect();
    }
    if base_size.is_empty() && !sizes.is_empty() {
        base_size = sizes[sizes.len() / 2].clone();
    }
    if sizes.is_empty() && rules.is_empty() {
        return Err(PatternError::CadParse(
            "no SIZE LIST or RULE entries found in .rul content".into(),
        ));
    }

    Ok(GradingTableSpec {
        base_size,
        sizes,
        rules,
    })
}

fn strip_prefix_ci<'a>(orig: &'a str, upper: &str, prefix_upper: &str) -> Option<&'a str> {
    if upper.starts_with(prefix_upper) {
        Some(&orig[prefix_upper.len()..])
    } else {
        None
    }
}

// ============================================================================
// OBJ UV Inverse 2D Pattern & Automatic Sewing Seam Extraction
// ============================================================================

/// Result of inverse OBJ UV 2D pattern & sewing seam extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjExtractResult {
    pub panels: Vec<PanelSpecV2>,
    pub seams: Vec<SeamSpecV2>,
    pub island_count: usize,
}

/// Parse a 3D `.obj` garment mesh (`v`, `vt`, `f v/vt ...`), partition into UV islands,
/// extract clean 2D `PanelSpecV2` boundaries per island, and automatically synthesize
/// `SeamSpecV2` sewing constraints where distinct UV islands share a 3D boundary edge.
pub fn extract_panels_from_obj_uv(
    obj_text: &str,
    uv_scale_m: f32,
    default_fabric: &str,
    pd_mm: f32,
) -> Result<ObjExtractResult, PatternError> {
    let mut verts_3d: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    // Each triangle stores [(v_idx, vt_idx); 3]
    let mut tris: Vec<[(usize, usize); 3]> = Vec::new();

    for raw_line in obj_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                verts_3d.push([x, y, z]);
            }
            Some("vt") => {
                let u: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                uvs.push([u * uv_scale_m, v * uv_scale_m]);
            }
            Some("f") => {
                let mut face_idx: Vec<(usize, usize)> = Vec::new();
                for tok in parts {
                    let segs: Vec<&str> = tok.split('/').collect();
                    if segs.len() < 2 || segs[1].is_empty() {
                        return Err(PatternError::CadParse(
                            "OBJ face missing UV texture coordinate index (expected v/vt)".into(),
                        ));
                    }
                    let vi = segs[0]
                        .parse::<isize>()
                        .map_err(|_| PatternError::CadParse(format!("bad v index '{tok}'")))?;
                    let ti = segs[1]
                        .parse::<isize>()
                        .map_err(|_| PatternError::CadParse(format!("bad vt index '{tok}'")))?;
                    let v_u = if vi > 0 {
                        (vi - 1) as usize
                    } else {
                        (verts_3d.len() as isize + vi) as usize
                    };
                    let t_u = if ti > 0 {
                        (ti - 1) as usize
                    } else {
                        (uvs.len() as isize + ti) as usize
                    };
                    face_idx.push((v_u, t_u));
                }
                for k in 1..face_idx.len().saturating_sub(1) {
                    tris.push([face_idx[0], face_idx[k], face_idx[k + 1]]);
                }
            }
            _ => {}
        }
    }

    if tris.is_empty() || uvs.is_empty() {
        return Err(PatternError::CadParse(
            "OBJ contains no textured triangles".into(),
        ));
    }

    // Connected components of triangles in UV space (shared vt indices)
    let mut vt_to_tris: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        for &(_, vt) in tri {
            vt_to_tris.entry(vt).or_default().push(ti);
        }
    }

    let mut tri_island = vec![usize::MAX; tris.len()];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    for ti in 0..tris.len() {
        if tri_island[ti] != usize::MAX {
            continue;
        }
        let iid = islands.len();
        let mut stack = vec![ti];
        let mut members = Vec::new();
        tri_island[ti] = iid;
        while let Some(cur) = stack.pop() {
            members.push(cur);
            for &(_, vt) in &tris[cur] {
                if let Some(adj) = vt_to_tris.get(&vt) {
                    for &nt in adj {
                        if tri_island[nt] == usize::MAX {
                            tri_island[nt] = iid;
                            stack.push(nt);
                        }
                    }
                }
            }
        }
        islands.push(members);
    }

    let mut panels: Vec<PanelSpecV2> = Vec::with_capacity(islands.len());
    // Track 3D boundary edge -> list of (panel_id, edge_name) for automatic seam discovery
    let mut shared_3d_edges: HashMap<(usize, usize), Vec<(String, String)>> = HashMap::new();

    for (iid, tri_ids) in islands.iter().enumerate() {
        let mut dir_uv_edges: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        for &ti in tri_ids {
            let t = tris[ti];
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                dir_uv_edges.insert((a.1, b.1), (a.0, b.0));
            }
        }
        let mut next_uv: HashMap<usize, usize> = HashMap::new();
        let mut edge_3d_map: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        for (&(ta, tb), &(va, vb)) in &dir_uv_edges {
            if !dir_uv_edges.contains_key(&(tb, ta)) {
                next_uv.insert(ta, tb);
                edge_3d_map.insert((ta, tb), (va, vb));
            }
        }
        // Trace boundary cycle
        let mut visited: HashSet<usize> = HashSet::new();
        let mut best_cycle: Vec<usize> = Vec::new();
        let starts: Vec<usize> = next_uv.keys().copied().collect();
        for s in starts {
            if visited.contains(&s) {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur = s;
            while visited.insert(cur) {
                cyc.push(cur);
                if let Some(&nx) = next_uv.get(&cur) {
                    cur = nx;
                    if cur == s {
                        break;
                    }
                } else {
                    break;
                }
            }
            if cyc.len() > best_cycle.len() {
                best_cycle = cyc;
            }
        }
        if best_cycle.len() < 3 {
            continue;
        }
        let mut loop_pts: Vec<[f32; 2]> = best_cycle.iter().map(|&vt| uvs[vt]).collect();
        let reversed = signed_area_2d(&loop_pts) < 0.0;
        if reversed {
            loop_pts.reverse();
            best_cycle.reverse();
        }
        let pid = format!("obj_panel_{iid}");
        let m = loop_pts.len();
        let mut named_edges = Vec::with_capacity(m);
        for k in 0..m {
            let kn = (k + 1) % m;
            let ename = format!("edge_{k}");
            named_edges.push(NamedEdge {
                name: ename.clone(),
                vertex_indices: vec![k, kn],
            });
            let (ta, tb) = (best_cycle[k], best_cycle[kn]);
            let vpair = edge_3d_map
                .get(&(ta, tb))
                .or_else(|| edge_3d_map.get(&(tb, ta)));
            if let Some(&(va, vb)) = vpair {
                let key = if va < vb { (va, vb) } else { (vb, va) };
                shared_3d_edges
                    .entry(key)
                    .or_default()
                    .push((pid.clone(), ename));
            }
        }

        panels.push(PanelSpecV2 {
            id: pid,
            fabric: default_fabric.into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: pd_mm,
            mesh_mode: MeshMode::Tri,
            outer_loop: loop_pts,
            named_edges,
            holes: vec![],
            internal_lines: vec![],
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
            ..Default::default()
        });
    }

    // Group shared 3D boundary edges between pairs of panels into M:N SeamSpecV2 entries
    let mut pair_edges: HashMap<(String, String), (Vec<EdgeRef>, Vec<EdgeRef>)> = HashMap::new();
    for entries in shared_3d_edges.values() {
        if entries.len() == 2 && entries[0].0 != entries[1].0 {
            let (p0, e0) = &entries[0];
            let (p1, e1) = &entries[1];
            let key = if p0 < p1 {
                (p0.clone(), p1.clone())
            } else {
                (p1.clone(), p0.clone())
            };
            let entry = pair_edges.entry(key).or_default();
            if p0 < p1 {
                entry.0.push(EdgeRef {
                    panel: p0.clone(),
                    edge: e0.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                });
                entry.1.push(EdgeRef {
                    panel: p1.clone(),
                    edge: e1.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                });
            } else {
                entry.0.push(EdgeRef {
                    panel: p1.clone(),
                    edge: e1.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                });
                entry.1.push(EdgeRef {
                    panel: p0.clone(),
                    edge: e0.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                });
            }
        }
    }

    let mut seams = Vec::new();
    for (idx, ((pa, pb), (em, en))) in pair_edges.into_iter().enumerate() {
        seams.push(SeamSpecV2 {
            id: format!("obj_seam_{idx}_{pa}_{pb}"),
            side_m: em,
            side_n: en,
            reverse: ReverseMode::Auto,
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
        });
    }

    Ok(ObjExtractResult {
        island_count: panels.len(),
        panels,
        seams,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rect_panel(id: &str, w: f32, h: f32) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
            fabric: "cotton_poplin".into(),
            grain_deg: 15.0,
            outer_loop: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            named_edges: vec![
                NamedEdge { name: "edge_0".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "edge_1".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "edge_2".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "edge_3".into(), vertex_indices: vec![3, 0] },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn blocks_insert_roundtrip_and_flat_dxf_compat() {
        let p1 = sample_rect_panel("front_bodice", 0.25, 0.40);
        let p2 = sample_rect_panel("back_bodice", 0.26, 0.42);
        let dxf = export_panels_to_aama_dxf(&[p1.clone(), p2.clone()]);

        assert!(dxf.contains("SECTION\n2\nBLOCKS"));
        assert!(dxf.contains("0\nBLOCK\n"));
        assert!(dxf.contains("0\nINSERT\n"));

        let imported = import_panels_from_aama_dxf(&dxf, "cotton_poplin", 15.0).unwrap();
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].id, "front_bodice");
        assert_eq!(imported[1].id, "back_bodice");
        assert!((signed_area_2d(&imported[0].outer_loop) - 0.10).abs() < 1e-4);
        assert!((signed_area_2d(&imported[1].outer_loop) - 0.26 * 0.42).abs() < 1e-4);
        assert!((imported[0].grain_deg - 15.0).abs() < 0.2);

        // Verify flat ENTITIES-only DXF with explicit INSERT scale/translation still imports cleanly
        let scaled_insert_dxf = "\
0
SECTION
2
HEADER
9
$INSUNITS
70
4
0
ENDSEC
0
SECTION
2
BLOCKS
0
BLOCK
8
0
2
unit_sq
70
0
10
0.0
20
0.0
30
0.0
0
LWPOLYLINE
8
1
90
4
70
1
10
0.0
20
0.0
10
100.0
20
0.0
10
100.0
20
100.0
10
0.0
20
100.0
0
ENDBLK
8
0
0
ENDSEC
0
SECTION
2
ENTITIES
0
INSERT
8
0
2
unit_sq
10
50.0
20
25.0
41
2.0
42
2.0
50
0.0
0
ENDSEC
0
EOF
";
        let scaled = import_panels_from_aama_dxf(scaled_insert_dxf, "denim", 12.0).unwrap();
        assert_eq!(scaled.len(), 1);
        assert_eq!(scaled[0].id, "unit_sq");
        // 100mm * 2.0 = 200mm = 0.2m square -> area 0.04 m^2
        assert!((signed_area_2d(&scaled[0].outer_loop) - 0.04).abs() < 1e-4);
    }

    #[test]
    fn arc_and_lwpolyline_bulge_export_import() {
        // Panel with straight bottom/sides and semicircular arched top (bulge = 1.0)
        // Width = 0.20 m, straight height = 0.10 m, semicircle radius = 0.10 m -> area = 0.02 + pi*0.01/2
        let panel = PanelSpecV2 {
            id: "arched_pocket".into(),
            fabric: "denim".into(),
            outer_loop: vec![[0.0, 0.0], [0.20, 0.0], [0.20, 0.10], [0.0, 0.10]],
            anchors: vec![
                AnchorPoint2D { id: "a0".into(), pos: [0.0, 0.0], corner: true },
                AnchorPoint2D { id: "a1".into(), pos: [0.20, 0.0], corner: true },
                AnchorPoint2D { id: "a2".into(), pos: [0.20, 0.10], corner: true },
                AnchorPoint2D { id: "a3".into(), pos: [0.0, 0.10], corner: true },
            ],
            curve_edges: vec![
                CurveEdge {
                    id: "bottom".into(),
                    name: "bottom".into(),
                    start_anchor: "a0".into(),
                    end_anchor: "a1".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "right".into(),
                    name: "right".into(),
                    start_anchor: "a1".into(),
                    end_anchor: "a2".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "arch_top".into(),
                    name: "arch_top".into(),
                    start_anchor: "a2".into(),
                    end_anchor: "a3".into(),
                    curve: CurveSegmentKind::Arc { bulge: 1.0 },
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "left".into(),
                    name: "left".into(),
                    start_anchor: "a3".into(),
                    end_anchor: "a0".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
            ],
            ..Default::default()
        };
        panel.validate_brep().unwrap();

        let dxf = export_panels_to_aama_dxf(&[panel]);
        assert!(dxf.contains("\n42\n1.000000"), "expected bulge code 42 in DXF output");

        let imp = import_panels_from_aama_dxf(&dxf, "denim", 12.0).unwrap();
        assert_eq!(imp.len(), 1);
        imp[0].validate_brep().unwrap();
        assert!(
            imp[0]
                .curve_edges
                .iter()
                .any(|e| matches!(e.curve, CurveSegmentKind::Arc { bulge } if (bulge - 1.0).abs() < 1e-4)),
            "expected preserved Arc bulge = 1.0"
        );
        let expected_area: f64 = 0.20 * 0.10 + 0.5 * std::f64::consts::PI * 0.10 * 0.10;
        let got_area = signed_area_2d(&imp[0].outer_loop);
        assert!(
            (got_area - expected_area).abs() / expected_area < 0.015,
            "arc area mismatch: got {got_area}, expected {expected_area}"
        );

        // Also test standalone DXF ARC + LINE stitching in flat ENTITIES
        let arc_dxf = "\
0
SECTION
2
HEADER
9
$INSUNITS
70
4
0
ENDSEC
0
SECTION
2
ENTITIES
0
LINE
8
1
10
0.0
20
0.0
11
200.0
21
0.0
0
LINE
8
1
10
200.0
20
0.0
11
200.0
21
100.0
0
ARC
8
1
10
100.0
20
100.0
40
100.0
50
0.0
51
180.0
0
LINE
8
1
10
0.0
20
100.0
11
0.0
21
0.0
0
ENDSEC
0
EOF
";
        let imp_arc = import_panels_from_aama_dxf(arc_dxf, "denim", 12.0).unwrap();
        assert_eq!(imp_arc.len(), 1);
        assert!(
            imp_arc[0]
                .curve_edges
                .iter()
                .any(|e| matches!(e.curve, CurveSegmentKind::Arc { bulge } if (bulge - 1.0).abs() < 1e-3))
        );
        let area_arc = signed_area_2d(&imp_arc[0].outer_loop);
        assert!((area_arc - expected_area).abs() / expected_area < 0.015);
    }

    #[test]
    fn spline_cubic_and_quadratic_roundtrip() {
        let panel = PanelSpecV2 {
            id: "armhole_panel".into(),
            fabric: "cotton_poplin".into(),
            outer_loop: vec![[0.0, 0.0], [0.20, 0.0], [0.20, 0.30], [0.0, 0.30]],
            anchors: vec![
                AnchorPoint2D { id: "a0".into(), pos: [0.0, 0.0], corner: true },
                AnchorPoint2D { id: "a1".into(), pos: [0.20, 0.0], corner: true },
                AnchorPoint2D { id: "a2".into(), pos: [0.20, 0.30], corner: true },
                AnchorPoint2D { id: "a3".into(), pos: [0.0, 0.30], corner: true },
            ],
            curve_edges: vec![
                CurveEdge {
                    id: "hem".into(),
                    name: "hem".into(),
                    start_anchor: "a0".into(),
                    end_anchor: "a1".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "armhole".into(),
                    name: "armhole".into(),
                    start_anchor: "a1".into(),
                    end_anchor: "a2".into(),
                    curve: CurveSegmentKind::CubicBezier {
                        ctrl1: [0.14, 0.08],
                        ctrl2: [0.15, 0.22],
                    },
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "shoulder".into(),
                    name: "shoulder".into(),
                    start_anchor: "a2".into(),
                    end_anchor: "a3".into(),
                    curve: CurveSegmentKind::QuadraticBezier {
                        ctrl: [0.10, 0.34],
                    },
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "center".into(),
                    name: "center".into(),
                    start_anchor: "a3".into(),
                    end_anchor: "a0".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
            ],
            ..Default::default()
        };
        panel.validate_brep().unwrap();

        let dxf = export_panels_to_aama_dxf(&[panel]);
        assert!(dxf.contains("0\nSPLINE\n"));

        let imp = import_panels_from_aama_dxf(&dxf, "cotton_poplin", 12.0).unwrap();
        assert_eq!(imp.len(), 1);
        imp[0].validate_brep().unwrap();
        assert!(
            imp[0]
                .curve_edges
                .iter()
                .any(|e| matches!(e.curve, CurveSegmentKind::CubicBezier { .. })),
            "expected CubicBezier preserved from SPLINE"
        );
        assert!(
            imp[0]
                .curve_edges
                .iter()
                .any(|e| matches!(e.curve, CurveSegmentKind::QuadraticBezier { .. })),
            "expected QuadraticBezier preserved from SPLINE"
        );
        assert!(imp[0].outer_loop.len() > 20, "expected densely sampled spline boundary");
    }

    #[test]
    fn layer_4_notches_roundtrip() {
        let mut panel = sample_rect_panel("sleeve_cap", 0.30, 0.40);
        panel.notches = vec![
            NotchSpec {
                id: "front_notch".into(),
                edge: "edge_0".into(),
                u: 0.35,
                depth_mm: 5.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::Slit,
            },
            NotchSpec {
                id: "back_double_notch".into(),
                edge: "edge_1".into(),
                u: 0.60,
                depth_mm: 4.5,
                width_mm: 3.0,
                count: 2,
                shape: NotchShape::Slit,
            },
        ];

        let dxf = export_panels_to_aama_dxf(&[panel]);
        assert!(dxf.contains("0\nLINE\n8\n4\n"));

        let imp = import_panels_from_aama_dxf(&dxf, "cotton_poplin", 12.0).unwrap();
        assert_eq!(imp.len(), 1);
        assert_eq!(imp[0].notches.len(), 2, "expected 2 reconstructed notches (single + clustered double)");

        let n0 = imp[0].notches.iter().find(|n| n.edge == "edge_0").unwrap();
        assert!((n0.u - 0.35).abs() < 1e-2, "notch u mismatch: {}", n0.u);
        assert_eq!(n0.count, 1);
        assert!((n0.depth_mm - 5.0).abs() < 0.2);

        let n1 = imp[0].notches.iter().find(|n| n.edge == "edge_1").unwrap();
        assert!((n1.u - 0.60).abs() < 1e-2, "double notch u mismatch: {}", n1.u);
        assert_eq!(n1.count, 2);
    }

    #[test]
    fn layer_1_cut_vs_layer_14_sew_separation() {
        let mut panel = sample_rect_panel("tailored_front", 0.20, 0.30);
        // 10 mm seam allowance around the 0.20 x 0.30 Sew Line -> 0.22 x 0.32 Cut Line
        panel.seam_allowance_default_mm = 10.0;
        panel.cut_loop = vec![
            [-0.01, -0.01],
            [0.21, -0.01],
            [0.21, 0.31],
            [-0.01, 0.31],
        ];

        let dxf = export_panels_to_aama_dxf(&[panel]);
        assert!(dxf.contains("0\nLWPOLYLINE\n8\n1\n"));
        assert!(dxf.contains("0\nLWPOLYLINE\n8\n14\n"));

        let imp = import_panels_from_aama_dxf(&dxf, "wool_suiting", 12.0).unwrap();
        assert_eq!(imp.len(), 1);
        let p = &imp[0];
        let sew_area = signed_area_2d(&p.outer_loop);
        let cut_area = signed_area_2d(&p.cut_loop);
        assert!((sew_area - 0.20 * 0.30).abs() < 1e-4, "Sew Line area mismatch: {sew_area}");
        assert!((cut_area - 0.22 * 0.32).abs() < 1e-4, "Cut Line area mismatch: {cut_area}");
        assert!(cut_area > sew_area);
    }

    #[test]
    fn astm_d6673_rul_export_import_roundtrip() {
        let table = GradingTableSpec {
            base_size: "M".into(),
            sizes: vec!["XS".into(), "S".into(), "M".into(), "L".into(), "XL".into()],
            rules: vec![
                PointGradeRule {
                    anchor_or_vertex: "shoulder_tip".into(),
                    dx_mm_per_size: 4.5,
                    dy_mm_per_size: 2.0,
                },
                PointGradeRule {
                    anchor_or_vertex: "side_hem".into(),
                    dx_mm_per_size: 10.0,
                    dy_mm_per_size: -3.25,
                },
            ],
        };

        let rul = export_grading_rul("front_bodice", &table);
        assert!(rul.contains("UNITS: METRIC"));
        assert!(rul.contains("NUMBER OF SIZES: 5"));
        assert!(rul.contains("SIZE LIST: XS S M L XL"));
        assert!(rul.contains("SAMPLE SIZE: M"));
        assert!(rul.contains("RULE: shoulder_tip"));
        assert!(rul.contains("DELTA 4.5000 2.0000"));

        let imported = import_grading_rul(&rul).unwrap();
        assert_eq!(imported.base_size, "M");
        assert_eq!(imported.sizes, table.sizes);
        assert_eq!(imported.rules.len(), 2);
        assert_eq!(imported.rules[0].anchor_or_vertex, "shoulder_tip");
        assert!((imported.rules[0].dx_mm_per_size - 4.5).abs() < 1e-4);
        assert!((imported.rules[0].dy_mm_per_size - 2.0).abs() < 1e-4);
        assert_eq!(imported.rules[1].anchor_or_vertex, "side_hem");
        assert!((imported.rules[1].dx_mm_per_size - 10.0).abs() < 1e-4);
        assert!((imported.rules[1].dy_mm_per_size + 3.25).abs() < 1e-4);

        // Also test inline `RULE: <id> / DELTA <dx> <dy>` and imperial units conversion
        let inline_rul = "\
AUTHOR: Test Studio
VERSION: 1.0
UNITS: IMPERIAL
NUMBER OF SIZES: 3
SIZE LIST: S M L
SAMPLE SIZE: M
RULE: 0 / DELTA 0.50 -0.25
";
        let imp_inline = import_grading_rul(inline_rul).unwrap();
        assert_eq!(imp_inline.sizes, vec!["S", "M", "L"]);
        assert_eq!(imp_inline.rules.len(), 1);
        assert!((imp_inline.rules[0].dx_mm_per_size - 12.7).abs() < 1e-3);
        assert!((imp_inline.rules[0].dy_mm_per_size + 6.35).abs() < 1e-3);
    }
}
