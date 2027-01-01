//! Marvelous Designer-grade 2D Pattern Operations:
//! - Offset as Internal Line & Seam Allowance (miter-limited polygon offsetting)
//! - Cut & Cut-and-Sew (arbitrary line slicing into two clean CCW panels + seam)
//! - Merge Patterns along shared edge
//! - Unfold (half-pattern -> full symmetric pattern) & Clone Symmetric Pattern
//! - Edge V-Dart, Internal Diamond Dart, and Dart Rotation / Transfer
//! - Slash & Spread (Fullness: Pivot angular flare & Parallel gather spread)
//! - Pleats Fold Generator (Knife, Box, Inverted)
//! - Rule-Based Grading & Notches

use crate::PatternError;
use crate::curve::{dist2d, extract_named_edge_points, polyline_arc_length, sample_polyline_at_u};
use garment_ir::{
    ArrangeSpecV2, BvGroup, EdgeRef, InternalLine, NamedEdge, PanelSpecV2, ReverseMode,
    SeamSpecV2, SeamType, SublayerOrder,
};
use serde::{Deserialize, Serialize};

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

/// Miter-limited polygon offsetting (`offset_m > 0` expands outward, `< 0` insets inward).
pub fn offset_polygon_miter(
    loop_pts: &[[f32; 2]],
    offset_m: f32,
    miter_limit: f32,
) -> Result<Vec<[f32; 2]>, PatternError> {
    let pts = clean_loop_ccw(loop_pts);
    let n = pts.len();
    if n < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: "polygon".into(),
            reason: "fewer than 3 distinct vertices".into(),
        });
    }
    let m_lim = miter_limit.clamp(1.2, 6.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p_prev = pts[(i + n - 1) % n];
        let p_curr = pts[i];
        let p_next = pts[(i + 1) % n];

        let e0 = [p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]];
        let e1 = [p_next[0] - p_curr[0], p_next[1] - p_curr[1]];
        let l0 = e0[0].hypot(e0[1]).max(1e-8);
        let l1 = e1[0].hypot(e1[1]).max(1e-8);
        // Outward normals for CCW polygon: right-hand perpendicular (dy, -dx)
        let n0 = [e0[1] / l0, -e0[0] / l0];
        let n1 = [e1[1] / l1, -e1[0] / l1];

        let bx = n0[0] + n1[0];
        let by = n0[1] + n1[1];
        let blen = bx.hypot(by);
        if blen < 1e-6 {
            out.push([p_curr[0] + n0[0] * offset_m, p_curr[1] + n0[1] * offset_m]);
        } else {
            let b_hat = [bx / blen, by / blen];
            let cos_half = (b_hat[0] * n0[0] + b_hat[1] * n0[1]).max(1.0 / m_lim);
            let scale = offset_m / cos_half;
            out.push([p_curr[0] + b_hat[0] * scale, p_curr[1] + b_hat[1] * scale]);
        }
    }
    if signed_area_2d(&out) <= 1e-9 {
        return Err(PatternError::InvalidParam {
            param: "offset_m".into(),
            reason: "offset collapsed polygon to zero or negative area".into(),
        });
    }
    Ok(out)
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

/// Add uniform outward seam allowance around the entire panel boundary.
pub fn add_seam_allowance(panel: &PanelSpecV2, allowance_m: f32) -> Result<PanelSpecV2, PatternError> {
    if !allowance_m.is_finite() || allowance_m < 0.0 {
        return Err(PatternError::InvalidParam {
            param: "allowance_m".into(),
            reason: "must be >= 0".into(),
        });
    }
    let new_loop = offset_polygon_miter(&panel.outer_loop, allowance_m, 3.5)?;
    let mut out = panel.clone();
    out.outer_loop = new_loop;
    Ok(out)
}

/// Clip a simple 2D polygon against a half-plane `dot(p - p0, normal) >= 0`.
fn clip_polygon_halfplane(poly: &[[f32; 2]], p0: [f32; 2], normal: [f32; 2]) -> Vec<[f32; 2]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    let side = |p: [f32; 2]| -> f64 {
        ((p[0] - p0[0]) as f64) * (normal[0] as f64) + ((p[1] - p0[1]) as f64) * (normal[1] as f64)
    };
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = side(a);
        let db = side(b);
        let a_in = da >= -1e-7;
        let b_in = db >= -1e-7;
        if a_in {
            out.push(a);
        }
        if (da > 1e-7 && db < -1e-7) || (da < -1e-7 && db > 1e-7) {
            let t = (da / (da - db)) as f32;
            out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
        }
        let _ = b_in;
    }
    clean_loop_ccw(&out)
}

/// Output of Marvelous Designer "Cut" / "Cut & Sew".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutAndSewResult {
    pub panel_a: PanelSpecV2,
    pub panel_b: PanelSpecV2,
    pub seam: Option<SeamSpecV2>,
}

/// Marvelous Designer "Cut" / "Cut & Sew": slice a panel along infinite line `(p0, p1)`
/// into two valid CCW sub-panels, tagging the shared cut edge on both and optionally generating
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
    let dir = [p1[0] - p0[0], p1[1] - p0[1]];
    let len = dir[0].hypot(dir[1]);
    if len < 1e-6 {
        return Err(PatternError::InvalidParam {
            param: "cut_line".into(),
            reason: "cut line endpoints coincide".into(),
        });
    }
    let n_pos = [-dir[1] / len, dir[0] / len];
    let n_neg = [dir[1] / len, -dir[0] / len];

    let loop_a = clip_polygon_halfplane(&panel.outer_loop, p0, n_pos);
    let loop_b = clip_polygon_halfplane(&panel.outer_loop, p0, n_neg);
    if loop_a.len() < 3 || loop_b.len() < 3 || signed_area_2d(&loop_a) < 1e-7 || signed_area_2d(&loop_b) < 1e-7 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "cut line did not split panel into two non-empty regions".into(),
        });
    }

    let find_cut_edge = |poly: &[[f32; 2]]| -> NamedEdge {
        let m = poly.len();
        let on_line = |p: [f32; 2]| -> bool {
            ((p[0] - p0[0]) * n_pos[0] + (p[1] - p0[1]) * n_pos[1]).abs() < 2e-4
        };
        let mut best_chain: Vec<usize> = Vec::new();
        for i in 0..m {
            let j = (i + 1) % m;
            if on_line(poly[i]) && on_line(poly[j]) {
                best_chain = vec![i, j];
                break;
            }
        }
        NamedEdge {
            name: "cut_edge".into(),
            vertex_indices: best_chain,
        }
    };

    let build_sub = |new_id: &str, new_loop: Vec<[f32; 2]>| -> PanelSpecV2 {
        let mut edges = vec![find_cut_edge(&new_loop)];
        // Add perimeter edge chains for remaining boundary segments
        let m = new_loop.len();
        let cut_pair = edges[0].vertex_indices.clone();
        for i in 0..m {
            let j = (i + 1) % m;
            if cut_pair == vec![i, j] {
                continue;
            }
            edges.push(NamedEdge {
                name: format!("edge_{i}"),
                vertex_indices: vec![i, j],
            });
        }
        let holes: Vec<Vec<[f32; 2]>> = panel
            .holes
            .iter()
            .filter(|h| !h.is_empty() && h.iter().all(|&pt| point_in_poly_2d(pt, &new_loop)))
            .cloned()
            .collect();
        let zones = panel
            .zones
            .iter()
            .filter(|z| z.polygon_2d.iter().any(|&pt| point_in_poly_2d(pt, &new_loop)))
            .cloned()
            .collect();
        PanelSpecV2 {
            id: new_id.into(),
            fabric: panel.fabric.clone(),
            layer: panel.layer,
            grain_deg: panel.grain_deg,
            particle_distance_mm: panel.particle_distance_mm,
            mesh_mode: panel.mesh_mode,
            outer_loop: new_loop,
            named_edges: edges,
            holes,
            internal_lines: Vec::new(),
            zones,
            local_refinements: Vec::new(),
            arrange: panel.arrange.clone(),
        }
    };

    let panel_a = build_sub(id_a, loop_a);
    let panel_b = build_sub(id_b, loop_b);
    let seam = if sew {
        Some(SeamSpecV2 {
            id: seam_id.into(),
            side_m: vec![EdgeRef {
                panel: id_a.into(),
                edge: "cut_edge".into(),
                t0: 0.0,
                t1: 1.0,
            }],
            side_n: vec![EdgeRef {
                panel: id_b.into(),
                edge: "cut_edge".into(),
                t0: 0.0,
                t1: 1.0,
            }],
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
        })
    } else {
        None
    };

    Ok(CutAndSewResult {
        panel_a,
        panel_b,
        seam,
    })
}

/// Marvelous Designer "Merge": rigidly align `panel_b`'s `edge_b` onto `panel_a`'s `edge_a`
/// and splice both loops into a single unified CCW panel.
pub fn merge_panels_along_edge(
    panel_a: &PanelSpecV2,
    edge_a: &str,
    panel_b: &PanelSpecV2,
    edge_b: &str,
    merged_id: &str,
) -> Result<PanelSpecV2, PatternError> {
    let (idx_a, pts_a) = extract_named_edge_points(panel_a, edge_a)?;
    let (idx_b, pts_b) = extract_named_edge_points(panel_b, edge_b)?;

    // Rigid 2D transform mapping edge_b end -> edge_a start and edge_b start -> edge_a end
    // (opposite winding so panel_b lies outside panel_a along the shared edge)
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

    // Walk outer_loop of A skipping interior of edge_a, then splice transformed outer_loop of B
    let na = panel_a.outer_loop.len();
    let nb = panel_b.outer_loop.len();
    let mut merged: Vec<[f32; 2]> = Vec::with_capacity(na + nb);

    // Start at end of edge_a and walk around A back to start of edge_a
    let a_start = idx_a[0];
    let a_end = *idx_a.last().unwrap();
    let mut cur = a_end;
    for _ in 0..na {
        merged.push(panel_a.outer_loop[cur]);
        if cur == a_start {
            break;
        }
        cur = (cur + 1) % na;
    }

    // Now walk around B from b_end (which aligns with a_start) to b_start (which aligns with a_end)
    let b_start = idx_b[0];
    let b_end = *idx_b.last().unwrap();
    cur = (b_end + 1) % nb;
    for _ in 0..nb {
        if cur == b_start {
            break;
        }
        merged.push(xform(panel_b.outer_loop[cur]));
        cur = (cur + 1) % nb;
    }

    let cleaned = clean_loop_ccw(&merged);
    if cleaned.len() < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: merged_id.into(),
            reason: "merged loop collapsed".into(),
        });
    }
    let m = cleaned.len();
    let named_edges = (0..m)
        .map(|i| NamedEdge {
            name: format!("edge_{i}"),
            vertex_indices: vec![i, (i + 1) % m],
        })
        .collect();

    Ok(PanelSpecV2 {
        id: merged_id.into(),
        fabric: panel_a.fabric.clone(),
        layer: panel_a.layer,
        grain_deg: panel_a.grain_deg,
        particle_distance_mm: panel_a.particle_distance_mm.min(panel_b.particle_distance_mm),
        mesh_mode: panel_a.mesh_mode,
        outer_loop: cleaned,
        named_edges,
        holes: panel_a
            .holes
            .iter()
            .cloned()
            .chain(panel_b.holes.iter().map(|h| h.iter().map(|&p| xform(p)).collect()))
            .collect(),
        internal_lines: panel_a.internal_lines.clone(),
        zones: panel_a.zones.clone(),
        local_refinements: panel_a.local_refinements.clone(),
        arrange: panel_a.arrange.clone(),
    })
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

/// Marvelous Designer "Unfold": mirror a half-pattern across a named fold edge (e.g. `center_front`)
/// into a single seamless symmetric full-width panel, mirroring holes and internal lines.
pub fn unfold_panel_along_edge(
    panel: &PanelSpecV2,
    fold_edge_name: &str,
    new_id: &str,
) -> Result<PanelSpecV2, PatternError> {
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

    // Collect open boundary chain from f_end -> ... -> f_start (excluding fold interior)
    let mut half_chain: Vec<[f32; 2]> = Vec::new();
    let mut cur = f_end;
    for _ in 0..n {
        half_chain.push(panel.outer_loop[cur]);
        if cur == f_start {
            break;
        }
        cur = (cur + 1) % n;
    }

    // Mirror chain in reverse order (skipping endpoints which lie on the fold line)
    let mut full_loop = half_chain.clone();
    if half_chain.len() > 2 {
        for &pt in half_chain[1..half_chain.len() - 1].iter().rev() {
            full_loop.push(reflect_across_line(pt, p0, p1));
        }
    }
    let cleaned = clean_loop_ccw(&full_loop);

    // Mirror holes & internal lines
    let mut holes = panel.holes.clone();
    for h in &panel.holes {
        let mut mh: Vec<[f32; 2]> = h.iter().map(|&pt| reflect_across_line(pt, p0, p1)).collect();
        mh.reverse();
        holes.push(mh);
    }
    let mut internal_lines = panel.internal_lines.clone();
    // Add center fold guide as an internal line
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

    let m = cleaned.len();
    let named_edges = (0..m)
        .map(|i| NamedEdge {
            name: format!("edge_{i}"),
            vertex_indices: vec![i, (i + 1) % m],
        })
        .collect();

    Ok(PanelSpecV2 {
        id: new_id.into(),
        fabric: panel.fabric.clone(),
        layer: panel.layer,
        grain_deg: panel.grain_deg,
        particle_distance_mm: panel.particle_distance_mm,
        mesh_mode: panel.mesh_mode,
        outer_loop: cleaned,
        named_edges,
        holes,
        internal_lines,
        zones: panel.zones.clone(),
        local_refinements: panel.local_refinements.clone(),
        arrange: panel.arrange.clone(),
    })
}

/// Marvelous Designer "Symmetric Pattern": clone a left/right mirrored pattern with preserved
/// named edges (re-indexed for CCW winding) and mirrored 3D Bounding Volume arrangement.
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
    // Mirroring reverses orientation, so reverse vertex order to keep CCW winding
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

    Ok(PanelSpecV2 {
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
    })
}

/// Cut an edge V-dart into a named boundary edge and generate its dart-closing `SeamSpecV2`.
pub fn add_edge_dart(
    panel: &PanelSpecV2,
    edge_name: &str,
    u_center: f32,
    dart_width_m: f32,
    dart_depth_m: f32,
    dart_seam_id: &str,
) -> Result<(PanelSpecV2, SeamSpecV2), PatternError> {
    if !dart_width_m.is_finite() || dart_width_m <= 1e-4 || !dart_depth_m.is_finite() || dart_depth_m <= 1e-4 {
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
    let (p_left, tan) = sample_polyline_at_u(&pts_e, uc - half_u)?;
    let (p_mid, _) = sample_polyline_at_u(&pts_e, uc)?;
    let (p_right, _) = sample_polyline_at_u(&pts_e, uc + half_u)?;

    // Inward normal for CCW boundary is left-hand perpendicular (-ty, tx)
    let in_n = [-tan[1], tan[0]];
    let apex = [
        p_mid[0] + in_n[0] * dart_depth_m,
        p_mid[1] + in_n[1] * dart_depth_m,
    ];

    // Insert [p_left, apex, p_right] into the segment containing u_center
    let e_start = idx_e[0];
    let e_end = *idx_e.last().unwrap();
    let mut new_loop = Vec::with_capacity(panel.outer_loop.len() + 3);
    let mut dart_left_idx = 0usize;
    let mut dart_apex_idx = 0usize;
    let mut dart_right_idx = 0usize;
    let n = panel.outer_loop.len();

    // Locate where edge_start sits and splice cleanly
    let mut i = 0usize;
    while i < n {
        new_loop.push(panel.outer_loop[i]);
        if i == e_start {
            // Skip intermediate vertices along this edge and replace with p_left -> apex -> p_right
            dart_left_idx = new_loop.len();
            new_loop.push(p_left);
            dart_apex_idx = new_loop.len();
            new_loop.push(apex);
            dart_right_idx = new_loop.len();
            new_loop.push(p_right);
            // Advance i until vertex just before e_end (if forward contiguous)
            if e_end > e_start {
                i = e_end;
                continue;
            }
        }
        i += 1;
    }

    let mut out = panel.clone();
    out.outer_loop = new_loop;
    let left_name = format!("{dart_seam_id}_leg_a");
    let right_name = format!("{dart_seam_id}_leg_b");
    out.named_edges.push(NamedEdge {
        name: left_name.clone(),
        vertex_indices: vec![dart_left_idx, dart_apex_idx],
    });
    out.named_edges.push(NamedEdge {
        name: right_name.clone(),
        vertex_indices: vec![dart_apex_idx, dart_right_idx],
    });

    let seam = SeamSpecV2 {
        id: dart_seam_id.into(),
        side_m: vec![EdgeRef {
            panel: panel.id.clone(),
            edge: left_name,
            t0: 0.0,
            t1: 1.0,
        }],
        side_n: vec![EdgeRef {
            panel: panel.id.clone(),
            edge: right_name,
            t0: 0.0,
            t1: 1.0,
        }],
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
    };

    Ok((out, seam))
}

/// Marvelous Designer "Rotate Dart" (Classic Tailoring Dart Transfer):
/// Closes an existing edge dart `(dart_leg_a, dart_leg_b)` around `pivot_xy` and opens the
/// exact angular wedge at `target_edge_name` (`target_u`), preserving panel surface area.
pub fn rotate_dart(
    panel: &PanelSpecV2,
    dart_leg_a: &str,
    dart_leg_b: &str,
    pivot_xy: [f32; 2],
    target_edge_name: &str,
    target_u: f32,
) -> Result<(PanelSpecV2, f32), PatternError> {
    let (idx_a, pts_a) = extract_named_edge_points(panel, dart_leg_a)?;
    let (_idx_b, pts_b) = extract_named_edge_points(panel, dart_leg_b)?;
    let (_, pts_t) = extract_named_edge_points(panel, target_edge_name)?;
    let (slash_pt, _) = sample_polyline_at_u(&pts_t, target_u)?;

    // Measure angular opening of source dart relative to pivot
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
    let rot_angle = -dart_angle; // rotates leg_b onto leg_a to close the source dart
    let (sin_r, cos_r) = rot_angle.sin_cos();

    let ang_slash = (slash_pt[1] - pivot_xy[1]).atan2(slash_pt[0] - pivot_xy[0]);
    let rotate_pt = |p: [f32; 2]| -> [f32; 2] {
        let rx = p[0] - pivot_xy[0];
        let ry = p[1] - pivot_xy[1];
        [
            pivot_xy[0] + rx * cos_r - ry * sin_r,
            pivot_xy[1] + rx * sin_r + ry * cos_r,
        ]
    };

    // Determine angular sector between source dart leg_b and target slash point
    let in_sector = |p: [f32; 2]| -> bool {
        let a = (p[1] - pivot_xy[1]).atan2(p[0] - pivot_xy[0]);
        let mut d_from_b = a - ang_b;
        while d_from_b < 0.0 {
            d_from_b += std::f32::consts::TAU;
        }
        let mut d_slash = ang_slash - ang_b;
        while d_slash < 0.0 {
            d_slash += std::f32::consts::TAU;
        }
        d_from_b <= d_slash + 1e-4
    };

    // Remove the old dart apex vertex and rotate the mobile sector
    let apex_idx = *idx_a.last().unwrap();
    let mut new_loop = Vec::with_capacity(panel.outer_loop.len() + 2);
    for (i, &p) in panel.outer_loop.iter().enumerate() {
        if i == apex_idx {
            continue;
        }
        if in_sector(p) {
            new_loop.push(rotate_pt(p));
        } else {
            new_loop.push(p);
        }
    }
    // Insert the newly opened dart wedge at slash_pt -> pivot_xy -> rotated(slash_pt)
    let slash_rot = rotate_pt(slash_pt);
    let insert_pos = new_loop
        .iter()
        .enumerate()
        .min_by(|(_, p), (_, q)| {
            dist2d(**p, slash_pt)
                .partial_cmp(&dist2d(**q, slash_pt))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    new_loop.splice(insert_pos..insert_pos, [slash_pt, pivot_xy, slash_rot]);
    let cleaned = clean_loop_ccw(&new_loop);
    let m = cleaned.len();
    let mut out = panel.clone();
    out.outer_loop = cleaned;
    out.named_edges = (0..m)
        .map(|i| NamedEdge {
            name: format!("edge_{i}"),
            vertex_indices: vec![i, (i + 1) % m],
        })
        .collect();
    Ok((out, dart_angle.abs().to_degrees()))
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

/// Marvelous Designer "Fullness (Slash & Spread)":
/// Cuts from `slash_edge_name` at `slash_u` toward `hinge_xy`, spreads the mobile half by
/// `amount` (degrees in `PivotAngleDeg` mode or meters in `ParallelMeters` mode), and preserves
/// a clean, non-self-intersecting CCW outer boundary.
pub fn slash_and_spread(
    panel: &PanelSpecV2,
    slash_edge_name: &str,
    slash_u: f32,
    hinge_xy: [f32; 2],
    amount: f32,
    mode: SpreadMode,
) -> Result<PanelSpecV2, PatternError> {
    if !amount.is_finite() || amount.abs() < 1e-5 {
        return Err(PatternError::InvalidParam {
            param: "amount".into(),
            reason: "spread amount must be finite and non-zero".into(),
        });
    }
    let (_, pts_e) = extract_named_edge_points(panel, slash_edge_name)?;
    let (slash_pt, _) = sample_polyline_at_u(&pts_e, slash_u)?;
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

    let xform = |p: [f32; 2]| -> [f32; 2] {
        let side = (p[0] - hinge_xy[0]) * mobile_n[0] + (p[1] - hinge_xy[1]) * mobile_n[1];
        if side <= 0.0 {
            return p;
        }
        match mode {
            SpreadMode::PivotAngleDeg => {
                // Rotate outward (negative angle opens wedge toward mobile_n)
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

    let mut new_loop = Vec::with_capacity(panel.outer_loop.len() + 2);
    for &p in &panel.outer_loop {
        new_loop.push(xform(p));
    }
    let cleaned = clean_loop_ccw(&new_loop);
    let mut out = panel.clone();
    out.outer_loop = cleaned;
    out.internal_lines.push(InternalLine {
        id: format!("slash_{slash_edge_name}"),
        points_2d: vec![hinge_xy, slash_pt],
        fold_angle_deg: None,
        fold_strength: 0.0,
    });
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
    Ok(out)
}
