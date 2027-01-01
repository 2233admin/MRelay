//! Parametric 2D Curve B-Rep kernel for MRelay Garment Core v0.3.0.
//!
//! Provides:
//! - `promote_panel_to_brep`: Promote polyline `outer_loop` + `named_edges` into `AnchorPoint2D` + `CurveEdge` B-Rep.
//! - `tessellate_brep_to_sew_loop`: Adaptively sample `CurveEdge`s (`Line`, `QuadraticBezier`, `CubicBezier`, `Arc`)
//!   into the CCW `outer_loop` (Sew Line) while rebuilding exact `named_edges`.
//! - `compute_non_destructive_cut_loop`: Compute outward Cut Line from per-edge `CurveEdge.seam_allowance_mm`
//!   (falling back to `panel.seam_allowance_default_mm`) with self-intersection trimming/clipping,
//!   leaving `outer_loop` (Sew Line) completely untouched.
//! - `propagate_symmetry_edit`: Propagate B-Rep, polyline, notches, internal lines, holes, zones,
//!   and optionally mirrored seams across `SymmetryLinkSpec` graphs (`InstanceClone`, `SymmetricMirrorX`,
//!   `SymmetricMirrorY`, `SymmetricAxis`).

use crate::PatternError;
use crate::curve::{dist2d, sample_curve_segment};
use crate::ops::{clean_loop_ccw, offset_polygon_variable, signed_area_2d};
use garment_ir::{
    AnchorPoint2D, ArrangeSpecV2, BvGroup, CurveEdge, CurveSegmentKind, EdgeRef, EdgeRemapEntry,
    InternalLine, LocalZone, NamedEdge, NotchSpec, PanelSpecV2, PointGradeRule, SeamSpecV2,
    SymmetryLinkSpec, SymmetryRelationKind, TopologyRemapReport,
};
use std::collections::{HashMap, HashSet, VecDeque};

/// Promote a polyline `PanelSpecV2` to an explicit parametric B-Rep (`anchors` + `curve_edges`)
/// when B-Rep fields are not already populated.
pub fn promote_panel_to_brep(panel: &PanelSpecV2) -> PanelSpecV2 {
    if !panel.anchors.is_empty() && !panel.curve_edges.is_empty() {
        return panel.clone();
    }
    let mut out = panel.clone();
    let n = out.outer_loop.len();
    if n < 3 {
        return out;
    }

    // Map directed boundary segments (u, v) -> named edge label & mark corner endpoints
    let mut seg_name: HashMap<(usize, usize), String> = HashMap::with_capacity(n);
    let mut corners: HashSet<usize> = HashSet::new();
    for ne in &out.named_edges {
        if ne.vertex_indices.len() >= 2 {
            corners.insert(ne.vertex_indices[0]);
            corners.insert(*ne.vertex_indices.last().unwrap());
            for w in ne.vertex_indices.windows(2) {
                seg_name.insert((w[0], w[1]), ne.name.clone());
            }
        }
    }
    if corners.is_empty() {
        for i in 0..n {
            corners.insert(i);
        }
    }

    let mut anchors = Vec::with_capacity(n);
    for (i, &pos) in out.outer_loop.iter().enumerate() {
        anchors.push(AnchorPoint2D {
            id: format!("a_{i}"),
            pos,
            corner: corners.contains(&i),
        });
    }

    let mut curve_edges = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let name = seg_name
            .get(&(i, j))
            .cloned()
            .unwrap_or_else(|| format!("edge_{i}"));
        curve_edges.push(CurveEdge {
            id: format!("ce_{i}"),
            name,
            start_anchor: format!("a_{i}"),
            end_anchor: format!("a_{j}"),
            curve: CurveSegmentKind::Line,
            seam_allowance_mm: out.seam_allowance_default_mm.max(0.0),
        });
    }

    out.anchors = anchors;
    out.curve_edges = curve_edges;
    out
}

/// Adaptively tessellate `panel.curve_edges` (`Line`, `QuadraticBezier`, `CubicBezier`, `Arc`)
/// into the CCW Sew Line (`panel.outer_loop`) and rebuild exact `panel.named_edges` preserving
/// every `CurveEdge.name`.
pub fn tessellate_brep_to_sew_loop(
    panel: &mut PanelSpecV2,
    chord_tol_m: f32,
) -> Result<(), PatternError> {
    if !chord_tol_m.is_finite() || chord_tol_m <= 0.0 {
        return Err(PatternError::InvalidParam {
            param: "chord_tol_m".into(),
            reason: "must be finite and > 0".into(),
        });
    }
    if panel.curve_edges.is_empty() {
        if panel.outer_loop.len() >= 3 {
            return Ok(());
        }
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "panel has neither curve_edges nor a valid outer_loop".into(),
        });
    }
    panel
        .validate_brep()
        .map_err(|e| PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: e.to_string(),
        })?;

    let anchor_map: HashMap<&str, [f32; 2]> = panel
        .anchors
        .iter()
        .map(|a| (a.id.as_str(), a.pos))
        .collect();

    let mut new_loop: Vec<[f32; 2]> = Vec::new();
    let mut raw_edges: Vec<(String, Vec<usize>)> = Vec::with_capacity(panel.curve_edges.len());

    let push_point = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
        if let Some(&last) = pts.last()
            && dist2d(last, p) <= 1e-6
        {
            return pts.len() - 1;
        }
        if pts.len() >= 2 && dist2d(pts[0], p) <= 1e-6 {
            return 0;
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    for (edge_idx, ce) in panel.curve_edges.iter().enumerate() {
        let p0 = *anchor_map
            .get(ce.start_anchor.as_str())
            .ok_or_else(|| PatternError::InvalidGeometry {
                panel: panel.id.clone(),
                reason: format!("unknown start_anchor '{}'", ce.start_anchor),
            })?;
        let p1 = *anchor_map
            .get(ce.end_anchor.as_str())
            .ok_or_else(|| PatternError::InvalidGeometry {
                panel: panel.id.clone(),
                reason: format!("unknown end_anchor '{}'", ce.end_anchor),
            })?;
        let sampled = sample_curve_segment(p0, p1, &ce.curve, chord_tol_m);
        let is_last = edge_idx + 1 == panel.curve_edges.len();
        let mut chain: Vec<usize> = Vec::with_capacity(sampled.len());
        for (k, &pt) in sampled.iter().enumerate() {
            let is_closing = is_last && k + 1 == sampled.len() && !new_loop.is_empty() && dist2d(new_loop[0], pt) <= 1e-4;
            let idx = if is_closing {
                0
            } else {
                push_point(&mut new_loop, pt)
            };
            if chain.last().copied() != Some(idx) {
                chain.push(idx);
            }
        }
        if chain.len() >= 2 {
            raw_edges.push((ce.name.clone(), chain));
        }
    }

    // Remove duplicate closing point if last vertex coincides with vertex 0
    if new_loop.len() > 3 && dist2d(new_loop[0], *new_loop.last().unwrap()) <= 1e-6 {
        let last_idx = new_loop.len() - 1;
        new_loop.pop();
        for (_, chain) in &mut raw_edges {
            for idx in chain.iter_mut() {
                if *idx == last_idx {
                    *idx = 0;
                }
            }
            chain.dedup();
        }
    }

    // Merge consecutive CurveEdges that share the exact same name into one NamedEdge
    let mut named_edges: Vec<NamedEdge> = Vec::with_capacity(raw_edges.len());
    for (name, chain) in raw_edges {
        if let Some(prev) = named_edges.last_mut()
            && prev.name == name
        {
            for idx in chain {
                if prev.vertex_indices.last().copied() != Some(idx) {
                    prev.vertex_indices.push(idx);
                }
            }
            continue;
        }
        named_edges.push(NamedEdge {
            name,
            vertex_indices: chain,
        });
    }
    // Merge wrap-around if first and last NamedEdge share the same name
    if named_edges.len() > 1 && named_edges[0].name == named_edges.last().unwrap().name {
        let tail = named_edges.pop().unwrap();
        let mut combined = tail.vertex_indices;
        for &idx in &named_edges[0].vertex_indices {
            if combined.last().copied() != Some(idx) {
                combined.push(idx);
            }
        }
        named_edges[0].vertex_indices = combined;
    }

    if new_loop.len() < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "tessellated B-Rep loop has fewer than 3 distinct vertices".into(),
        });
    }

    let area = signed_area_2d(&new_loop);
    if area.abs() <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "tessellated B-Rep loop has zero area".into(),
        });
    }
    if area < 0.0 {
        let n = new_loop.len();
        new_loop.reverse();
        for ne in &mut named_edges {
            ne.vertex_indices.reverse();
            for idx in &mut ne.vertex_indices {
                *idx = n - 1 - *idx;
            }
        }
        named_edges.reverse();
    }

    panel.outer_loop = new_loop;
    panel.named_edges = named_edges;
    Ok(())
}

/// Compute the outward non-destructive Cut Line polygon from per-edge `CurveEdge.seam_allowance_mm`
/// (falling back to `panel.seam_allowance_default_mm`) with self-intersection trimming/clipping.
///
/// The Sew Line (`panel.outer_loop`) is NEVER mutated.
pub fn compute_non_destructive_cut_loop(panel: &PanelSpecV2) -> Result<Vec<[f32; 2]>, PatternError> {
    if !panel.seam_allowance_default_mm.is_finite() || panel.seam_allowance_default_mm < 0.0 {
        return Err(PatternError::InvalidParam {
            param: "seam_allowance_default_mm".into(),
            reason: "must be finite and >= 0".into(),
        });
    }
    let n = panel.outer_loop.len();
    if n < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "outer_loop requires at least 3 vertices".into(),
        });
    }

    let default_m = panel.seam_allowance_default_mm * 0.001;

    // Map edge name / id -> per-edge allowance in meters (only override when > 0)
    let mut edge_sa_m: HashMap<&str, f32> = HashMap::new();
    for ce in &panel.curve_edges {
        if !ce.seam_allowance_mm.is_finite() || ce.seam_allowance_mm < 0.0 {
            return Err(PatternError::InvalidParam {
                param: format!("curve_edge.{}.seam_allowance_mm", ce.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        if ce.seam_allowance_mm > 0.0 {
            edge_sa_m.insert(ce.name.as_str(), ce.seam_allowance_mm * 0.001);
            edge_sa_m.insert(ce.id.as_str(), ce.seam_allowance_mm * 0.001);
        }
    }

    // Determine if outer_loop is CCW or CW so segment-offset indices match cleaned CCW order
    let area = signed_area_2d(&panel.outer_loop);
    if area.abs() <= 1e-9 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "outer_loop has zero area".into(),
        });
    }

    // Map directed boundary segment (u, v) on original outer_loop -> offset in meters
    let mut seg_offset: HashMap<(usize, usize), f32> = HashMap::with_capacity(n);
    for ne in &panel.named_edges {
        let sa = edge_sa_m
            .get(ne.name.as_str())
            .copied()
            .unwrap_or(default_m);
        for w in ne.vertex_indices.windows(2) {
            seg_offset.insert((w[0], w[1]), sa);
        }
    }

    // Build deduplicated CCW loop while keeping per-edge offsets aligned
    let mut pts: Vec<[f32; 2]> = Vec::with_capacity(n);
    let mut orig_indices: Vec<usize> = Vec::with_capacity(n);
    for (i, &p) in panel.outer_loop.iter().enumerate() {
        if pts.last().is_none_or(|&q| dist2d(p, q) > 1e-5) {
            pts.push(p);
            orig_indices.push(i);
        }
    }
    if pts.len() > 2 && dist2d(pts[0], *pts.last().unwrap()) <= 1e-5 {
        pts.pop();
        orig_indices.pop();
    }
    let reversed = signed_area_2d(&pts) < 0.0;
    if reversed {
        pts.reverse();
        orig_indices.reverse();
    }

    let m = pts.len();
    if m < 3 {
        return Err(PatternError::InvalidGeometry {
            panel: panel.id.clone(),
            reason: "outer_loop has fewer than 3 distinct vertices".into(),
        });
    }

    let mut offsets_m = Vec::with_capacity(m);
    let mut max_off = 0.0_f32;
    for i in 0..m {
        let u = orig_indices[i];
        let v = orig_indices[(i + 1) % m];
        let off = if !reversed {
            seg_offset
                .get(&(u, v))
                .or_else(|| seg_offset.get(&(v, u)))
                .copied()
                .unwrap_or(default_m)
        } else {
            seg_offset
                .get(&(v, u))
                .or_else(|| seg_offset.get(&(u, v)))
                .copied()
                .unwrap_or(default_m)
        };
        max_off = max_off.max(off);
        offsets_m.push(off);
    }

    if max_off <= 1e-7 {
        return Ok(clean_loop_ccw(&pts));
    }

    offset_polygon_variable(&pts, &offsets_m, 3.5)
}

#[inline]
fn transform_point_by_relation(p: [f32; 2], rel: &SymmetryRelationKind) -> [f32; 2] {
    match *rel {
        SymmetryRelationKind::InstanceClone => p,
        SymmetryRelationKind::SymmetricMirrorX { axis_x } => [2.0 * axis_x - p[0], p[1]],
        SymmetryRelationKind::SymmetricMirrorY { axis_y } => [p[0], 2.0 * axis_y - p[1]],
        SymmetryRelationKind::SymmetricAxis {
            axis_origin,
            axis_dir,
        } => {
            let len2 = (axis_dir[0] * axis_dir[0] + axis_dir[1] * axis_dir[1]).max(1e-12);
            let vx = p[0] - axis_origin[0];
            let vy = p[1] - axis_origin[1];
            let proj = (vx * axis_dir[0] + vy * axis_dir[1]) / len2;
            let qx = axis_origin[0] + proj * axis_dir[0];
            let qy = axis_origin[1] + proj * axis_dir[1];
            [2.0 * qx - p[0], 2.0 * qy - p[1]]
        }
    }
}

#[inline]
fn transform_vector_by_relation(v: [f32; 2], rel: &SymmetryRelationKind) -> [f32; 2] {
    match *rel {
        SymmetryRelationKind::InstanceClone => v,
        SymmetryRelationKind::SymmetricMirrorX { .. } => [-v[0], v[1]],
        SymmetryRelationKind::SymmetricMirrorY { .. } => [v[0], -v[1]],
        SymmetryRelationKind::SymmetricAxis { axis_dir, .. } => {
            let len2 = (axis_dir[0] * axis_dir[0] + axis_dir[1] * axis_dir[1]).max(1e-12);
            let proj = (v[0] * axis_dir[0] + v[1] * axis_dir[1]) / len2;
            [2.0 * proj * axis_dir[0] - v[0], 2.0 * proj * axis_dir[1] - v[1]]
        }
    }
}

#[inline]
fn is_reflection(rel: &SymmetryRelationKind) -> bool {
    !matches!(rel, SymmetryRelationKind::InstanceClone)
}

fn mirror_arrange(arr: &ArrangeSpecV2, rel: &SymmetryRelationKind) -> ArrangeSpecV2 {
    if !is_reflection(rel) {
        return arr.clone();
    }
    match arr {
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
    }
}

fn transform_panel_by_symmetry(
    src: &PanelSpecV2,
    dst_id: &str,
    existing_dst: Option<&PanelSpecV2>,
    rel: &SymmetryRelationKind,
) -> Result<PanelSpecV2, PatternError> {
    let reflect = is_reflection(rel);
    let n = src.outer_loop.len();

    // 1. outer_loop & named_edges
    let mut new_loop: Vec<[f32; 2]> = if reflect {
        src.outer_loop
            .iter()
            .rev()
            .map(|&p| transform_point_by_relation(p, rel))
            .collect()
    } else {
        src.outer_loop
            .iter()
            .map(|&p| transform_point_by_relation(p, rel))
            .collect()
    };
    let mut flipped_extra = false;
    if new_loop.len() >= 3 && signed_area_2d(&new_loop) < 0.0 {
        new_loop.reverse();
        flipped_extra = true;
    }
    let reverse_indices = reflect ^ flipped_extra;

    let named_edges: Vec<NamedEdge> = src
        .named_edges
        .iter()
        .map(|ne| {
            if reverse_indices {
                NamedEdge {
                    name: ne.name.clone(),
                    vertex_indices: ne
                        .vertex_indices
                        .iter()
                        .rev()
                        .map(|&i| n.saturating_sub(1).saturating_sub(i))
                        .collect(),
                }
            } else {
                ne.clone()
            }
        })
        .collect();

    // 2. Parametric B-Rep anchors & curve_edges
    let anchors: Vec<AnchorPoint2D> = src
        .anchors
        .iter()
        .map(|a| AnchorPoint2D {
            id: a.id.clone(),
            pos: transform_point_by_relation(a.pos, rel),
            corner: a.corner,
        })
        .collect();

    let curve_edges: Vec<CurveEdge> = if reflect {
        src.curve_edges
            .iter()
            .rev()
            .map(|ce| {
                // Reflection + direction reversal cancel bulge sign flip; cubic handles swap
                let curve = match ce.curve {
                    CurveSegmentKind::Line => CurveSegmentKind::Line,
                    CurveSegmentKind::QuadraticBezier { ctrl } => CurveSegmentKind::QuadraticBezier {
                        ctrl: transform_point_by_relation(ctrl, rel),
                    },
                    CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => CurveSegmentKind::CubicBezier {
                        ctrl1: transform_point_by_relation(ctrl2, rel),
                        ctrl2: transform_point_by_relation(ctrl1, rel),
                    },
                    CurveSegmentKind::Arc { bulge } => CurveSegmentKind::Arc { bulge },
                };
                CurveEdge {
                    id: ce.id.clone(),
                    name: ce.name.clone(),
                    start_anchor: ce.end_anchor.clone(),
                    end_anchor: ce.start_anchor.clone(),
                    curve,
                    seam_allowance_mm: ce.seam_allowance_mm,
                }
            })
            .collect()
    } else {
        src.curve_edges
            .iter()
            .map(|ce| {
                let curve = match ce.curve {
                    CurveSegmentKind::Line => CurveSegmentKind::Line,
                    CurveSegmentKind::QuadraticBezier { ctrl } => CurveSegmentKind::QuadraticBezier {
                        ctrl: transform_point_by_relation(ctrl, rel),
                    },
                    CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => CurveSegmentKind::CubicBezier {
                        ctrl1: transform_point_by_relation(ctrl1, rel),
                        ctrl2: transform_point_by_relation(ctrl2, rel),
                    },
                    CurveSegmentKind::Arc { bulge } => CurveSegmentKind::Arc { bulge },
                };
                CurveEdge {
                    id: ce.id.clone(),
                    name: ce.name.clone(),
                    start_anchor: ce.start_anchor.clone(),
                    end_anchor: ce.end_anchor.clone(),
                    curve,
                    seam_allowance_mm: ce.seam_allowance_mm,
                }
            })
            .collect()
    };

    // 3. Notches (flip u -> 1 - u when edge direction reversed)
    let notches: Vec<NotchSpec> = src
        .notches
        .iter()
        .map(|nc| NotchSpec {
            id: nc.id.clone(),
            edge: nc.edge.clone(),
            u: if reverse_indices {
                (1.0 - nc.u).clamp(0.0, 1.0)
            } else {
                nc.u
            },
            depth_mm: nc.depth_mm,
            width_mm: nc.width_mm,
            count: nc.count,
            shape: nc.shape,
        })
        .collect();

    // 4. Internal lines, holes, zones, grading rules
    let internal_lines: Vec<InternalLine> = src
        .internal_lines
        .iter()
        .map(|il| InternalLine {
            id: il.id.clone(),
            points_2d: il
                .points_2d
                .iter()
                .map(|&p| transform_point_by_relation(p, rel))
                .collect(),
            fold_angle_deg: il.fold_angle_deg,
            fold_strength: il.fold_strength,
        })
        .collect();

    let holes: Vec<Vec<[f32; 2]>> = src
        .holes
        .iter()
        .map(|h| {
            let mut nh: Vec<[f32; 2]> = h
                .iter()
                .map(|&p| transform_point_by_relation(p, rel))
                .collect();
            if reflect {
                nh.reverse();
            }
            nh
        })
        .collect();

    let zones: Vec<LocalZone> = src
        .zones
        .iter()
        .map(|z| {
            let mut poly: Vec<[f32; 2]> = z
                .polygon_2d
                .iter()
                .map(|&p| transform_point_by_relation(p, rel))
                .collect();
            if reflect {
                poly.reverse();
            }
            LocalZone {
                polygon_2d: poly,
                ..z.clone()
            }
        })
        .collect();

    let grading_rules: Vec<PointGradeRule> = src
        .grading_rules
        .iter()
        .map(|r| {
            let d = transform_vector_by_relation([r.dx_mm_per_size, r.dy_mm_per_size], rel);
            let anchor_or_vertex = if reverse_indices {
                if let Ok(idx) = r.anchor_or_vertex.parse::<usize>()
                    && idx < n
                {
                    (n - 1 - idx).to_string()
                } else {
                    r.anchor_or_vertex.clone()
                }
            } else {
                r.anchor_or_vertex.clone()
            };
            PointGradeRule {
                anchor_or_vertex,
                dx_mm_per_size: d[0],
                dy_mm_per_size: d[1],
            }
        })
        .collect();

    let arrange = existing_dst
        .and_then(|d| d.arrange.clone())
        .or_else(|| src.arrange.as_ref().map(|a| mirror_arrange(a, rel)));

    let mut dst = PanelSpecV2 {
        id: dst_id.into(),
        fabric: src.fabric.clone(),
        layer: existing_dst.map_or(src.layer, |d| d.layer),
        grain_deg: if reflect { -src.grain_deg } else { src.grain_deg },
        particle_distance_mm: src.particle_distance_mm,
        mesh_mode: src.mesh_mode,
        outer_loop: new_loop,
        named_edges,
        holes,
        internal_lines,
        zones,
        local_refinements: src.local_refinements.clone(),
        arrange,
        anchors,
        curve_edges,
        notches,
        seam_allowance_default_mm: src.seam_allowance_default_mm,
        cut_loop: Vec::new(),
        symmetry_group: src.symmetry_group.clone(),
        grading_rules,
        frozen: existing_dst.map_or(src.frozen, |d| d.frozen),
        strengthened: existing_dst.map_or(src.strengthened, |d| d.strengthened),
        strengthen_scale: src.strengthen_scale,
        deactivated: existing_dst.map_or(src.deactivated, |d| d.deactivated),
        deactivate_sewing: src.deactivate_sewing,
        solidify_strength: src.solidify_strength,
        solidify_angle_strength: src.solidify_angle_strength,
        shrinkage_warp: src.shrinkage_warp,
        shrinkage_weft: src.shrinkage_weft,
        thickness_mm: src.thickness_mm,
    };

    if !src.cut_loop.is_empty() || src.seam_allowance_default_mm > 0.0 {
        dst.cut_loop = compute_non_destructive_cut_loop(&dst)?;
    }

    Ok(dst)
}

type SeamSideKey = Vec<(String, String)>;
type SeamSignature = (SeamSideKey, SeamSideKey);

fn seam_signature(s: &SeamSpecV2) -> SeamSignature {
    let m: SeamSideKey = s
        .side_m
        .iter()
        .map(|e| (e.panel.clone(), e.edge.clone()))
        .collect();
    let n: SeamSideKey = s
        .side_n
        .iter()
        .map(|e| (e.panel.clone(), e.edge.clone()))
        .collect();
    if m <= n { (m, n) } else { (n, m) }
}

/// Propagate B-Rep geometry, `outer_loop`, `named_edges`, `notches`, `internal_lines`, `holes`,
/// `zones`, `cut_loop`, and optionally mirrored seams from `edited_panel_id` across all connected
/// `SymmetryLinkSpec` entries (`InstanceClone`, `SymmetricMirrorX`, `SymmetricMirrorY`, `SymmetricAxis`).
pub fn propagate_symmetry_edit(
    panels: &mut HashMap<String, PanelSpecV2>,
    seams: &mut Vec<SeamSpecV2>,
    edited_panel_id: &str,
    links: &[SymmetryLinkSpec],
) -> Result<TopologyRemapReport, PatternError> {
    if !panels.contains_key(edited_panel_id) {
        return Err(PatternError::InvalidParam {
            param: "edited_panel_id".into(),
            reason: format!("panel '{edited_panel_id}' not found in panel map"),
        });
    }

    // Build global partner lookup for seam mirroring across linked pairs
    let mut partner_map: HashMap<(String, String), (String, bool)> = HashMap::new();
    for link in links {
        let refl = is_reflection(&link.relation);
        partner_map.insert(
            (link.id.clone(), link.source_panel.clone()),
            (link.linked_panel.clone(), refl),
        );
        partner_map.insert(
            (link.id.clone(), link.linked_panel.clone()),
            (link.source_panel.clone(), refl),
        );
    }
    let mut any_partner: HashMap<String, (String, bool)> = HashMap::new();
    for link in links {
        let refl = is_reflection(&link.relation);
        any_partner
            .entry(link.source_panel.clone())
            .or_insert_with(|| (link.linked_panel.clone(), refl));
        any_partner
            .entry(link.linked_panel.clone())
            .or_insert_with(|| (link.source_panel.clone(), refl));
    }

    let mut report = TopologyRemapReport {
        op: "propagate_symmetry_edit".into(),
        ..Default::default()
    };

    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(edited_panel_id.to_string());
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(edited_panel_id.to_string());

    let mut existing_seam_sigs: HashSet<SeamSignature> =
        seams.iter().map(seam_signature).collect();

    while let Some(cur_id) = queue.pop_front() {
        for link in links {
            let target_id = if link.source_panel == cur_id {
                link.linked_panel.clone()
            } else if link.linked_panel == cur_id {
                link.source_panel.clone()
            } else {
                continue;
            };

            if visited.contains(&target_id) {
                continue;
            }
            let src_panel = panels[&cur_id].clone();
            let existing_dst = panels.get(&target_id).cloned();
            let new_dst = transform_panel_by_symmetry(
                &src_panel,
                &target_id,
                existing_dst.as_ref(),
                &link.relation,
            )?;

            let reflect = is_reflection(&link.relation);
            for ne in &src_panel.named_edges {
                report.remapped_edges.push(EdgeRemapEntry {
                    old_panel: cur_id.clone(),
                    old_edge: ne.name.clone(),
                    old_t0: 0.0,
                    old_t1: 1.0,
                    new_panel: target_id.clone(),
                    new_edge: ne.name.clone(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: reflect,
                });
            }

            panels.insert(target_id.clone(), new_dst);
            visited.insert(target_id.clone());
            queue.push_back(target_id.clone());

            if link.mirror_seams {
                let mut new_seams: Vec<SeamSpecV2> = Vec::new();
                for seam in seams.iter() {
                    let touches_cur = seam
                        .side_m
                        .iter()
                        .chain(seam.side_n.iter())
                        .any(|er| er.panel == cur_id);
                    if !touches_cur {
                        continue;
                    }
                    let map_er = |er: &EdgeRef| -> EdgeRef {
                        if er.panel == cur_id {
                            let (t0, t1) = if reflect {
                                (1.0 - er.t1, 1.0 - er.t0)
                            } else {
                                (er.t0, er.t1)
                            };
                            EdgeRef {
                                panel: target_id.clone(),
                                edge: er.edge.clone(),
                                t0: t0.clamp(0.0, 1.0),
                                t1: t1.clamp(0.0, 1.0),
                                target: er.target,
                            }
                        } else if let Some((partner_p, p_refl)) =
                            partner_map.get(&(link.id.clone(), er.panel.clone())).or_else(|| any_partner.get(&er.panel))
                        {
                            let (t0, t1) = if *p_refl {
                                (1.0 - er.t1, 1.0 - er.t0)
                            } else {
                                (er.t0, er.t1)
                            };
                            EdgeRef {
                                panel: partner_p.clone(),
                                edge: er.edge.clone(),
                                t0: t0.clamp(0.0, 1.0),
                                t1: t1.clamp(0.0, 1.0),
                                target: er.target,
                            }
                        } else {
                            er.clone()
                        }
                    };
                    let mut mirrored = seam.clone();
                    mirrored.id = format!("{}_sym_{}", seam.id, link.id);
                    mirrored.side_m = seam.side_m.iter().map(map_er).collect();
                    mirrored.side_n = seam.side_n.iter().map(map_er).collect();
                    let sig = seam_signature(&mirrored);
                    if existing_seam_sigs.insert(sig) {
                        new_seams.push(mirrored);
                    }
                }
                seams.extend(new_seams);
            }
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::has_self_intersections;
    use garment_ir::{NotchShape, ReverseMode, SeamType, SublayerOrder};

    fn make_curved_brep_panel() -> PanelSpecV2 {
        // 4 anchors forming a panel with Line, QuadraticBezier, CubicBezier, and Arc edges
        let anchors = vec![
            AnchorPoint2D { id: "a0".into(), pos: [0.0, 0.0], corner: true },
            AnchorPoint2D { id: "a1".into(), pos: [0.20, 0.0], corner: true },
            AnchorPoint2D { id: "a2".into(), pos: [0.20, 0.30], corner: true },
            AnchorPoint2D { id: "a3".into(), pos: [0.0, 0.30], corner: true },
        ];
        let curve_edges = vec![
            CurveEdge {
                id: "ce_bot".into(),
                name: "hem".into(),
                start_anchor: "a0".into(),
                end_anchor: "a1".into(),
                curve: CurveSegmentKind::Line,
                seam_allowance_mm: 20.0,
            },
            CurveEdge {
                id: "ce_right".into(),
                name: "side_seam".into(),
                start_anchor: "a1".into(),
                end_anchor: "a2".into(),
                curve: CurveSegmentKind::QuadraticBezier { ctrl: [0.24, 0.15] },
                seam_allowance_mm: 15.0,
            },
            CurveEdge {
                id: "ce_top".into(),
                name: "shoulder".into(),
                start_anchor: "a2".into(),
                end_anchor: "a3".into(),
                curve: CurveSegmentKind::Arc { bulge: -0.20 },
                seam_allowance_mm: 0.0, // falls back to panel.seam_allowance_default_mm
            },
            CurveEdge {
                id: "ce_left".into(),
                name: "center_front".into(),
                start_anchor: "a3".into(),
                end_anchor: "a0".into(),
                curve: CurveSegmentKind::CubicBezier {
                    ctrl1: [-0.02, 0.20],
                    ctrl2: [-0.02, 0.10],
                },
                seam_allowance_mm: 10.0,
            },
        ];
        PanelSpecV2 {
            id: "front_l".into(),
            anchors,
            curve_edges,
            seam_allowance_default_mm: 12.0,
            notches: vec![NotchSpec {
                id: "waist_notch".into(),
                edge: "side_seam".into(),
                u: 0.35,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::VNotch,
            }],
            internal_lines: vec![InternalLine {
                id: "dart_guide".into(),
                points_2d: vec![[0.10, 0.05], [0.10, 0.20]],
                fold_angle_deg: None,
                fold_strength: 0.0,
            }],
            holes: vec![vec![
                [0.05, 0.10],
                [0.05, 0.14],
                [0.08, 0.14],
                [0.08, 0.10],
            ]],
            ..Default::default()
        }
    }

    #[test]
    fn brep_tessellate_preserves_names_and_non_destructive_cut_loop() {
        let mut p = make_curved_brep_panel();
        tessellate_brep_to_sew_loop(&mut p, 0.001).expect("tessellate_brep_to_sew_loop");
        assert!(p.outer_loop.len() > 10);
        assert!(signed_area_2d(&p.outer_loop) > 0.06);
        let names: Vec<&str> = p.named_edges.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["hem", "side_seam", "shoulder", "center_front"]);

        let sew_before = p.outer_loop.clone();
        let cut = compute_non_destructive_cut_loop(&p).expect("compute_non_destructive_cut_loop");
        assert_eq!(p.outer_loop, sew_before, "Sew Line must remain untouched");
        assert!(signed_area_2d(&cut) > signed_area_2d(&p.outer_loop));
        assert!(!has_self_intersections(&cut), "cut_loop must have zero self-intersections");
    }

    #[test]
    fn promote_panel_to_brep_roundtrips_cleanly() {
        let p = PanelSpecV2 {
            id: "rect".into(),
            outer_loop: vec![[0.0, 0.0], [0.3, 0.0], [0.3, 0.4], [0.0, 0.4]],
            named_edges: vec![
                NamedEdge { name: "hem".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "side_r".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "top".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "side_l".into(), vertex_indices: vec![3, 0] },
            ],
            seam_allowance_default_mm: 10.0,
            ..Default::default()
        };
        let mut promoted = promote_panel_to_brep(&p);
        promoted.validate_brep().expect("valid promoted B-Rep");
        assert_eq!(promoted.anchors.len(), 4);
        assert_eq!(promoted.curve_edges.len(), 4);
        tessellate_brep_to_sew_loop(&mut promoted, 0.001).unwrap();
        assert!((signed_area_2d(&promoted.outer_loop) - 0.12).abs() < 1e-6);
        assert_eq!(promoted.named_edges.len(), 4);
    }

    #[test]
    fn propagate_symmetry_edit_all_relations_and_seams() {
        let mut src = make_curved_brep_panel();
        tessellate_brep_to_sew_loop(&mut src, 0.002).unwrap();

        let mut panels = HashMap::new();
        panels.insert("front_l".into(), src.clone());
        let mut seams = vec![SeamSpecV2 {
            id: "side_l".into(),
            side_m: vec![EdgeRef::boundary("front_l", "side_seam", 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary("back_full", "side_l", 0.0, 1.0)],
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
        }];
        let links = vec![
            SymmetryLinkSpec {
                id: "sym_x".into(),
                source_panel: "front_l".into(),
                linked_panel: "front_r".into(),
                relation: SymmetryRelationKind::SymmetricMirrorX { axis_x: 0.0 },
                mirror_seams: true,
            },
            SymmetryLinkSpec {
                id: "sym_y".into(),
                source_panel: "front_l".into(),
                linked_panel: "front_flip_y".into(),
                relation: SymmetryRelationKind::SymmetricMirrorY { axis_y: 0.15 },
                mirror_seams: false,
            },
            SymmetryLinkSpec {
                id: "sym_clone".into(),
                source_panel: "front_l".into(),
                linked_panel: "front_copy".into(),
                relation: SymmetryRelationKind::InstanceClone,
                mirror_seams: false,
            },
            SymmetryLinkSpec {
                id: "sym_diag".into(),
                source_panel: "front_l".into(),
                linked_panel: "front_diag".into(),
                relation: SymmetryRelationKind::SymmetricAxis {
                    axis_origin: [0.0, 0.0],
                    axis_dir: [1.0, 1.0],
                },
                mirror_seams: false,
            },
        ];

        let report = propagate_symmetry_edit(&mut panels, &mut seams, "front_l", &links)
            .expect("propagate_symmetry_edit");
        assert_eq!(panels.len(), 5);
        assert_eq!(seams.len(), 2, "expected mirrored seam for front_r");
        assert!(seams[1].side_m[0].panel == "front_r");
        assert!(!report.remapped_edges.is_empty());

        let src_area = signed_area_2d(&panels["front_l"].outer_loop);
        for id in ["front_r", "front_flip_y", "front_copy", "front_diag"] {
            let p = &panels[id];
            p.validate_brep().expect("mirrored B-Rep valid");
            assert!(
                (signed_area_2d(&p.outer_loop) - src_area).abs() < 1e-4,
                "area mismatch on {id}"
            );
            assert_eq!(p.notches.len(), 1);
            assert_eq!(p.internal_lines.len(), 1);
            assert_eq!(p.holes.len(), 1);
            // Re-tessellating the mirrored B-Rep must reproduce the exact same area!
            let mut retess = p.clone();
            tessellate_brep_to_sew_loop(&mut retess, 0.002).unwrap();
            assert!(
                (signed_area_2d(&retess.outer_loop) - src_area).abs() < 1e-3,
                "re-tessellated B-Rep area mismatch on {id}"
            );
        }
        // Reflected notch parameter u -> 1 - u
        assert!((panels["front_r"].notches[0].u - 0.65).abs() < 1e-5);
        assert!((panels["front_copy"].notches[0].u - 0.35).abs() < 1e-5);
    }
}
