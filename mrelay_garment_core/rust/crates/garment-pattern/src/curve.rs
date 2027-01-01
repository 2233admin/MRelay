//! Parametric Bezier curve drafting, Walk Pattern / Edge Trueing, and Smooth Curve corner fillets.

use crate::PatternError;
use garment_ir::{CurveSegmentKind, NamedEdge, PanelSpecV2};
use serde::{Deserialize, Serialize};

#[inline]
pub fn dist2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Evaluate cubic Bezier point at `t in [0, 1]`.
#[inline]
pub fn eval_cubic_bezier(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    [
        u2 * u * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t2 * t * p3[0],
        u2 * u * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t2 * t * p3[1],
    ]
}

/// Evaluate a parametric B-Rep curve segment (`Line`, `QuadraticBezier`, `CubicBezier`, or DXF `Arc { bulge }`)
/// at parameter `t in [0, 1]`.
pub fn evaluate_curve_segment(
    p0: [f32; 2],
    p1: [f32; 2],
    kind: &CurveSegmentKind,
    t: f32,
) -> [f32; 2] {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return p0;
    }
    if t >= 1.0 {
        return p1;
    }
    match *kind {
        CurveSegmentKind::Line => [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])],
        CurveSegmentKind::QuadraticBezier { ctrl } => {
            let u = 1.0 - t;
            [
                u * u * p0[0] + 2.0 * u * t * ctrl[0] + t * t * p1[0],
                u * u * p0[1] + 2.0 * u * t * ctrl[1] + t * t * p1[1],
            ]
        }
        CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => eval_cubic_bezier(p0, ctrl1, ctrl2, p1, t),
        CurveSegmentKind::Arc { bulge } => {
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let chord = dx.hypot(dy);
            if !bulge.is_finite() || bulge.abs() < 1e-7 || chord < 1e-8 {
                return [p0[0] + t * dx, p0[1] + t * dy];
            }
            // DXF bulge = tan(sweep / 4); cot(sweep / 2) = (1 - bulge^2) / (2 * bulge)
            let sweep = 4.0 * bulge.atan();
            let cot_half = (1.0 - bulge * bulge) / (2.0 * bulge);
            let mx = 0.5 * (p0[0] + p1[0]);
            let my = 0.5 * (p0[1] + p1[1]);
            // Left normal of chord: (-dy / chord, dx / chord)
            let h = 0.5 * chord * cot_half;
            let cx = mx + h * (-dy / chord);
            let cy = my + h * (dx / chord);
            let r = (p0[0] - cx).hypot(p0[1] - cy);
            let a0 = (p0[1] - cy).atan2(p0[0] - cx);
            let a = a0 + t * sweep;
            [cx + r * a.cos(), cy + r * a.sin()]
        }
    }
}

/// Adaptively sample a parametric B-Rep curve segment into an ordered polyline bounded by `chord_tol_m`.
pub fn sample_curve_segment(
    p0: [f32; 2],
    p1: [f32; 2],
    kind: &CurveSegmentKind,
    chord_tol_m: f32,
) -> Vec<[f32; 2]> {
    let tol = chord_tol_m.max(1e-5);
    match *kind {
        CurveSegmentKind::Line => vec![p0, p1],
        CurveSegmentKind::QuadraticBezier { ctrl } => {
            // Second derivative B''(t) = 2*(p0 - 2*ctrl + p1); chord error <= ||B''|| / (8 * n^2)
            let ddx = p0[0] - 2.0 * ctrl[0] + p1[0];
            let ddy = p0[1] - 2.0 * ctrl[1] + p1[1];
            let mag = ddx.hypot(ddy);
            let steps = if mag < tol * 0.25 {
                1
            } else {
                ((mag / (4.0 * tol)).sqrt().ceil() as usize).clamp(2, 128)
            };
            let mut out = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                out.push(evaluate_curve_segment(p0, p1, kind, i as f32 / steps as f32));
            }
            out
        }
        CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
            // Exact upper bound on ||B''(t)|| <= 6 * max(||p0 - 2*c1 + c2||, ||c1 - 2*c2 + p1||)
            let d1 = (p0[0] - 2.0 * ctrl1[0] + ctrl2[0]).hypot(p0[1] - 2.0 * ctrl1[1] + ctrl2[1]);
            let d2 = (ctrl1[0] - 2.0 * ctrl2[0] + p1[0]).hypot(ctrl1[1] - 2.0 * ctrl2[1] + p1[1]);
            let m2 = 6.0 * d1.max(d2);
            let steps = if m2 < tol * 0.5 {
                1
            } else {
                ((m2 / (8.0 * tol)).sqrt().ceil() as usize).clamp(2, 128)
            };
            let mut out = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                out.push(evaluate_curve_segment(p0, p1, kind, i as f32 / steps as f32));
            }
            out
        }
        CurveSegmentKind::Arc { bulge } => {
            let chord = dist2d(p0, p1);
            if !bulge.is_finite() || bulge.abs() < 1e-7 || chord < 1e-8 {
                return vec![p0, p1];
            }
            let sweep = 4.0 * bulge.atan().abs();
            let radius = 0.25 * chord * (bulge.abs() + 1.0 / bulge.abs());
            let cos_half = (1.0 - tol / radius.max(1e-6)).clamp(-1.0, 1.0);
            let max_dphi = (2.0 * cos_half.acos()).max(1e-3);
            let steps = ((sweep / max_dphi).ceil() as usize).clamp(2, 128);
            let mut out = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                out.push(evaluate_curve_segment(p0, p1, kind, i as f32 / steps as f32));
            }
            out
        }
    }
}

/// Adaptive curvature-aware cubic Bezier subdivision bounded by `max_chord_err_m`.
pub fn sample_cubic_bezier_adaptive(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    max_chord_err_m: f32,
    min_steps: usize,
    max_steps: usize,
) -> Vec<[f32; 2]> {
    let tol = max_chord_err_m.max(1e-5);
    let min_s = min_steps.max(2);
    let max_s = max_steps.max(min_s);
    // Estimate flatness error via control-polygon deviation from chord (p0, p3)
    let chord = [p3[0] - p0[0], p3[1] - p0[1]];
    let chord_len = chord[0].hypot(chord[1]).max(1e-6);
    let pt_dist_line = |p: [f32; 2]| -> f32 {
        let vx = p[0] - p0[0];
        let vy = p[1] - p0[1];
        (vx * chord[1] - vy * chord[0]).abs() / chord_len
    };
    let dev = pt_dist_line(p1).max(pt_dist_line(p2));
    // Cubic Bezier subdivision convergence is O(1/n^2)
    let est = ((dev / tol).sqrt().ceil() as usize * 2).clamp(min_s, max_s);
    let mut out = Vec::with_capacity(est + 1);
    for i in 0..=est {
        let t = i as f32 / est as f32;
        out.push(eval_cubic_bezier(p0, p1, p2, p3, t));
    }
    out
}

/// Total Euclidean arc length of an open 2D polyline in meters.
pub fn polyline_arc_length(pts: &[[f32; 2]]) -> f32 {
    pts.windows(2).map(|w| dist2d(w[0], w[1])).sum()
}

/// Sample a polyline at normalized arc-length `u in [0, 1]`, returning `(point, unit_tangent)`.
pub fn sample_polyline_at_u(pts: &[[f32; 2]], u: f32) -> Result<([f32; 2], [f32; 2]), PatternError> {
    if pts.len() < 2 {
        return Err(PatternError::InvalidParam {
            param: "pts".into(),
            reason: "polyline requires at least 2 points".into(),
        });
    }
    let total = polyline_arc_length(pts);
    if total < 1e-8 {
        return Ok((pts[0], [1.0, 0.0]));
    }
    let target = u.clamp(0.0, 1.0) * total;
    let mut acc = 0.0_f32;
    for w in pts.windows(2) {
        let seg = dist2d(w[0], w[1]);
        if acc + seg >= target || seg < 1e-10 {
            let t = if seg > 1e-10 {
                ((target - acc) / seg).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let pt = [w[0][0] + t * (w[1][0] - w[0][0]), w[0][1] + t * (w[1][1] - w[0][1])];
            let tan = if seg > 1e-10 {
                [(w[1][0] - w[0][0]) / seg, (w[1][1] - w[0][1]) / seg]
            } else {
                [1.0, 0.0]
            };
            return Ok((pt, tan));
        }
        acc += seg;
    }
    let n = pts.len();
    let seg = dist2d(pts[n - 2], pts[n - 1]).max(1e-8);
    Ok((
        pts[n - 1],
        [
            (pts[n - 1][0] - pts[n - 2][0]) / seg,
            (pts[n - 1][1] - pts[n - 2][1]) / seg,
        ],
    ))
}

/// Extract ordered 2D coordinates along a named edge of a panel.
pub fn extract_named_edge_points(
    panel: &PanelSpecV2,
    edge_name: &str,
) -> Result<(Vec<usize>, Vec<[f32; 2]>), PatternError> {
    let ne = panel
        .named_edges
        .iter()
        .find(|e| e.name == edge_name)
        .ok_or_else(|| PatternError::UnknownEdge {
            panel: panel.id.clone(),
            edge: edge_name.into(),
        })?;
    if ne.vertex_indices.len() < 2 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: format!("named edge '{edge_name}' has fewer than 2 indices"),
        });
    }
    let mut pts = Vec::with_capacity(ne.vertex_indices.len());
    for &idx in &ne.vertex_indices {
        if idx >= panel.outer_loop.len() {
            return Err(PatternError::InvalidGeometry {
                panel: panel.id.clone(),
                reason: format!("edge '{edge_name}' vertex index {idx} out of bounds"),
            });
        }
        pts.push(panel.outer_loop[idx]);
    }
    Ok((ne.vertex_indices.clone(), pts))
}

/// Marvelous Designer "Walk Pattern" edge length comparison report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WalkEdgeReport {
    pub panel_a: String,
    pub edge_a: String,
    pub panel_b: String,
    pub edge_b: String,
    pub len_a_mm: f32,
    pub len_b_mm: f32,
    pub diff_mm: f32,
    pub ease_pct: f32,
}

/// Measure and compare sewing lengths of two named pattern edges (MD Walk Pattern).
pub fn walk_edge_length(
    panel_a: &PanelSpecV2,
    edge_a: &str,
    panel_b: &PanelSpecV2,
    edge_b: &str,
) -> Result<WalkEdgeReport, PatternError> {
    let (_, pa) = extract_named_edge_points(panel_a, edge_a)?;
    let (_, pb) = extract_named_edge_points(panel_b, edge_b)?;
    let la = polyline_arc_length(&pa) * 1000.0;
    let lb = polyline_arc_length(&pb) * 1000.0;
    let diff = la - lb;
    let ease = if lb > 1e-4 { (diff / lb) * 100.0 } else { 0.0 };
    Ok(WalkEdgeReport {
        panel_a: panel_a.id.clone(),
        edge_a: edge_a.into(),
        panel_b: panel_b.id.clone(),
        edge_b: edge_b.into(),
        len_a_mm: la,
        len_b_mm: lb,
        diff_mm: diff,
        ease_pct: ease,
    })
}

/// Exact 2D rigid-body rolling frame produced by Marvelous Designer / CLO 3D "Walk Pattern"
/// when rolling `mobile`'s `mob_edge` tangent-to-tangent along `stationary`'s `stat_edge`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WalkPatternFrame {
    pub translation: [f32; 2],
    pub rotation_rad: f32,
    pub transformed_mobile_loop: Vec<[f32; 2]>,
    pub contact_point: [f32; 2],
    pub arc_length_diff_mm: f32,
    pub matched_notch_offsets_mm: Vec<(String, f32)>,
}

/// Compute the exact 2D rigid-body rolling transform that places `mobile`'s `mob_edge`
/// tangent-to-tangent outside `stationary`'s `stat_edge` at normalized walk parameter `u_walk in [0, 1]`.
pub fn walk_pattern_along_edge(
    stationary: &PanelSpecV2,
    stat_edge: &str,
    mobile: &PanelSpecV2,
    mob_edge: &str,
    u_walk: f32,
) -> Result<WalkPatternFrame, PatternError> {
    if !u_walk.is_finite() {
        return Err(PatternError::InvalidParam {
            param: "u_walk".into(),
            reason: "must be finite".into(),
        });
    }
    let (_, pts_s) = extract_named_edge_points(stationary, stat_edge)?;
    let (_, pts_m) = extract_named_edge_points(mobile, mob_edge)?;
    let len_s = polyline_arc_length(&pts_s);
    let len_m = polyline_arc_length(&pts_m);
    if len_s < 1e-6 || len_m < 1e-6 {
        return Err(PatternError::InvalidGeometry {
            panel: stationary.id.clone(),
            reason: "walk edge has zero arc length".into(),
        });
    }

    let u_s = u_walk.clamp(0.0, 1.0);
    // Arc-length matching without slipping; CCW sewing mates opposite edge directions
    // (s = 0 at start of stat_edge contacts end of mob_edge where u_m = 1).
    let s_walk = u_s * len_s;
    let u_m = (1.0 - (s_walk / len_m).clamp(0.0, 1.0)).clamp(0.0, 1.0);

    let (p_s, t_s) = sample_polyline_at_u(&pts_s, u_s)?;
    let (p_m, t_m) = sample_polyline_at_u(&pts_m, u_m)?;

    // Align R * t_m = -t_s so the mobile panel lies outside the stationary panel with opposing outward normals
    let ang_target = (-t_s[1]).atan2(-t_s[0]);
    let ang_mob = t_m[1].atan2(t_m[0]);
    let mut rotation_rad = ang_target - ang_mob;
    while rotation_rad > std::f32::consts::PI {
        rotation_rad -= std::f32::consts::TAU;
    }
    while rotation_rad <= -std::f32::consts::PI {
        rotation_rad += std::f32::consts::TAU;
    }

    let (sin_r, cos_r) = rotation_rad.sin_cos();
    let rot_pm = [
        p_m[0] * cos_r - p_m[1] * sin_r,
        p_m[0] * sin_r + p_m[1] * cos_r,
    ];
    let translation = [p_s[0] - rot_pm[0], p_s[1] - rot_pm[1]];

    let transformed_mobile_loop = mobile
        .outer_loop
        .iter()
        .map(|&p| {
            [
                p[0] * cos_r - p[1] * sin_r + translation[0],
                p[0] * sin_r + p[1] * cos_r + translation[1],
            ]
        })
        .collect();

    // Match notches on stat_edge against notches on mob_edge in physical arc-length mm from walk origin
    let stat_notches: Vec<_> = stationary
        .notches
        .iter()
        .filter(|n| n.edge == stat_edge)
        .collect();
    let mob_notches: Vec<_> = mobile
        .notches
        .iter()
        .filter(|n| n.edge == mob_edge)
        .collect();

    let mut matched_notch_offsets_mm = Vec::with_capacity(stat_notches.len());
    if !mob_notches.is_empty() {
        for ns in &stat_notches {
            let d_s_mm = ns.u.clamp(0.0, 1.0) * len_s * 1000.0;
            let matched = mob_notches
                .iter()
                .find(|nm| nm.id == ns.id)
                .copied()
                .or_else(|| {
                    mob_notches
                        .iter()
                        .min_by(|a, b| {
                            let da = ((1.0 - a.u.clamp(0.0, 1.0)) * len_m * 1000.0 - d_s_mm).abs();
                            let db = ((1.0 - b.u.clamp(0.0, 1.0)) * len_m * 1000.0 - d_s_mm).abs();
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .copied()
                });
            if let Some(nm) = matched {
                let d_m_mm = (1.0 - nm.u.clamp(0.0, 1.0)) * len_m * 1000.0;
                matched_notch_offsets_mm.push((ns.id.clone(), d_m_mm - d_s_mm));
            }
        }
    }

    Ok(WalkPatternFrame {
        translation,
        rotation_rad,
        transformed_mobile_loop,
        contact_point: p_s,
        arc_length_diff_mm: (len_s - len_m) * 1000.0,
        matched_notch_offsets_mm,
    })
}

/// True (adjust) a named edge's length to match `target_len_m` by smoothly translating the
/// moving end and proportionally scaling along the edge chord (MD Pattern Trueing).
pub fn true_edge_to_length(
    panel: &PanelSpecV2,
    edge_name: &str,
    target_len_m: f32,
) -> Result<PanelSpecV2, PatternError> {
    if !target_len_m.is_finite() || target_len_m <= 1e-4 {
        return Err(PatternError::InvalidParam {
            param: "target_len_m".into(),
            reason: "must be finite and > 0.1 mm".into(),
        });
    }
    let (indices, pts) = extract_named_edge_points(panel, edge_name)?;
    let cur_len = polyline_arc_length(&pts);
    if cur_len < 1e-6 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: format!("edge '{edge_name}' has zero length"),
        });
    }
    let scale = target_len_m / cur_len;
    let mut out = panel.clone();
    let anchor = pts[0];
    // Scale all vertices on the edge relative to its start anchor to achieve exact arc length
    for &idx in &indices[1..] {
        let p = out.outer_loop[idx];
        out.outer_loop[idx] = [
            anchor[0] + (p[0] - anchor[0]) * scale,
            anchor[1] + (p[1] - anchor[1]) * scale,
        ];
    }
    Ok(out)
}

/// Marvelous Designer "Smooth Curve": replace sharp corner at `vertex_idx` with a tangent-continuous
/// cubic Bezier fillet of radius `radius_m`, updating all `named_edges` index chains automatically.
pub fn round_corner_fillet(
    panel: &PanelSpecV2,
    vertex_idx: usize,
    radius_m: f32,
    samples: usize,
) -> Result<PanelSpecV2, PatternError> {
    let n = panel.outer_loop.len();
    if vertex_idx >= n || n < 3 {
        return Err(PatternError::InvalidParam {
            param: "vertex_idx".into(),
            reason: format!("vertex index {vertex_idx} out of range for loop of len {n}"),
        });
    }
    if !radius_m.is_finite() || radius_m <= 1e-5 {
        return Err(PatternError::InvalidParam {
            param: "radius_m".into(),
            reason: "must be > 0".into(),
        });
    }
    let prev_i = (vertex_idx + n - 1) % n;
    let next_i = (vertex_idx + 1) % n;
    let p_prev = panel.outer_loop[prev_i];
    let p_curr = panel.outer_loop[vertex_idx];
    let p_next = panel.outer_loop[next_i];

    let d1 = dist2d(p_prev, p_curr);
    let d2 = dist2d(p_curr, p_next);
    let trim = radius_m.min(0.45 * d1).min(0.45 * d2);
    if trim < 1e-5 {
        return Ok(panel.clone());
    }
    let t_in = [
        p_curr[0] + (p_prev[0] - p_curr[0]) * (trim / d1),
        p_curr[1] + (p_prev[1] - p_curr[1]) * (trim / d1),
    ];
    let t_out = [
        p_curr[0] + (p_next[0] - p_curr[0]) * (trim / d2),
        p_curr[1] + (p_next[1] - p_curr[1]) * (trim / d2),
    ];
    // Magic kappa ~0.55228475 for circular-arc-like cubic Bezier handles
    let k = 0.552_284_8_f32;
    let c1 = [
        t_in[0] + (p_curr[0] - t_in[0]) * k,
        t_in[1] + (p_curr[1] - t_in[1]) * k,
    ];
    let c2 = [
        t_out[0] + (p_curr[0] - t_out[0]) * k,
        t_out[1] + (p_curr[1] - t_out[1]) * k,
    ];
    let steps = samples.clamp(2, 32);
    let mut fillet = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        fillet.push(eval_cubic_bezier(t_in, c1, c2, t_out, s as f32 / steps as f32));
    }

    let mut new_loop = Vec::with_capacity(n + steps);
    let mut index_map: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &p) in panel.outer_loop.iter().enumerate() {
        if i == vertex_idx {
            let start = new_loop.len();
            new_loop.extend_from_slice(&fillet);
            index_map[i] = (start..new_loop.len()).collect();
        } else {
            let idx = new_loop.len();
            new_loop.push(p);
            index_map[i].push(idx);
        }
    }

    let mut new_edges = Vec::with_capacity(panel.named_edges.len());
    for ne in &panel.named_edges {
        let mut chain = Vec::new();
        for (pos, &old_v) in ne.vertex_indices.iter().enumerate() {
            let mapped = &index_map[old_v];
            if old_v == vertex_idx {
                if pos == 0 {
                    // Edge starts at corner -> start from fillet end (t_out)
                    chain.push(*mapped.last().unwrap());
                } else if pos + 1 == ne.vertex_indices.len() {
                    // Edge ends at corner -> end at fillet start (t_in)
                    chain.push(mapped[0]);
                } else {
                    chain.extend_from_slice(mapped);
                }
            } else {
                chain.push(mapped[0]);
            }
        }
        chain.dedup();
        new_edges.push(NamedEdge {
            name: ne.name.clone(),
            vertex_indices: chain,
        });
    }

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    out.named_edges = new_edges;
    Ok(out)
}
