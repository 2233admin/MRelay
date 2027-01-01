use crate::ruppert::{RefinementBand, dist_f64, local_h_at, point_to_segment_dist_f64};
use crate::MeshError;
use garment_ir::{CurveEdge, CurveSegmentKind, PanelSpecV2};
use std::collections::HashMap;

/// Evaluate a single parametric `CurveSegmentKind` at parameter `t in [0, 1]` in `f64`.
pub fn eval_curve_f64(p0: [f64; 2], p1: [f64; 2], curve: &CurveSegmentKind, t: f64) -> [f64; 2] {
    let t = t.clamp(0.0, 1.0);
    match *curve {
        CurveSegmentKind::Line => [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])],
        CurveSegmentKind::QuadraticBezier { ctrl } => {
            let c = [ctrl[0] as f64, ctrl[1] as f64];
            let u = 1.0 - t;
            [
                u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p1[0],
                u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p1[1],
            ]
        }
        CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
            let c1 = [ctrl1[0] as f64, ctrl1[1] as f64];
            let c2 = [ctrl2[0] as f64, ctrl2[1] as f64];
            let u = 1.0 - t;
            let u2 = u * u;
            let t2 = t * t;
            [
                u2 * u * p0[0] + 3.0 * u2 * t * c1[0] + 3.0 * u * t2 * c2[0] + t2 * t * p1[0],
                u2 * u * p0[1] + 3.0 * u2 * t * c1[1] + 3.0 * u * t2 * c2[1] + t2 * t * p1[1],
            ]
        }
        CurveSegmentKind::Arc { bulge } => {
            let b = bulge as f64;
            if b.abs() < 1e-8 {
                return [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])];
            }
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let chord = dx.hypot(dy);
            if chord < 1e-12 {
                return p0;
            }
            let sweep = 4.0 * b.atan();
            let r = chord * (1.0 + b * b) / (4.0 * b.abs());
            let d = chord * (1.0 - b * b) / (4.0 * b);
            let mx = 0.5 * (p0[0] + p1[0]);
            let my = 0.5 * (p0[1] + p1[1]);
            let nx = -dy / chord;
            let ny = dx / chord;
            let cx = mx + d * nx;
            let cy = my + d * ny;
            let start_ang = (p0[1] - cy).atan2(p0[0] - cx);
            let ang = start_ang + t * sweep;
            [cx + r * ang.cos(), cy + r * ang.sin()]
        }
    }
}

/// Evaluate exact arc-length-parameterized curve position for `u in [0, 1]`.
#[cfg(test)]
pub fn eval_curve_at_arc_u(p0: [f64; 2], p1: [f64; 2], curve: &CurveSegmentKind, u: f64) -> [f64; 2] {
    let u = u.clamp(0.0, 1.0);
    match curve {
        CurveSegmentKind::Line | CurveSegmentKind::Arc { .. } => eval_curve_f64(p0, p1, curve, u),
        CurveSegmentKind::QuadraticBezier { .. } | CurveSegmentKind::CubicBezier { .. } => {
            let lut = ArcLengthLut::build(p0, p1, curve, 256);
            let t = lut.t_for_u(u);
            eval_curve_f64(p0, p1, curve, t)
        }
    }
}

struct ArcLengthLut {
    cum_s: Vec<f64>,
    pts: Vec<[f64; 2]>,
    total_len: f64,
}

impl ArcLengthLut {
    fn build(p0: [f64; 2], p1: [f64; 2], curve: &CurveSegmentKind, steps: usize) -> Self {
        let n = steps.max(4);
        let mut cum_s = Vec::with_capacity(n + 1);
        let mut pts = Vec::with_capacity(n + 1);
        let mut prev = eval_curve_f64(p0, p1, curve, 0.0);
        cum_s.push(0.0);
        pts.push(prev);
        let mut acc = 0.0_f64;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            let cur = eval_curve_f64(p0, p1, curve, t);
            acc += dist_f64(prev, cur);
            cum_s.push(acc);
            pts.push(cur);
            prev = cur;
        }
        Self {
            cum_s,
            pts,
            total_len: acc,
        }
    }

    fn t_for_u(&self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        if self.total_len < 1e-12 {
            return u;
        }
        let target = u * self.total_len;
        let n = self.cum_s.len() - 1;
        let idx = self
            .cum_s
            .partition_point(|&s| s < target)
            .clamp(1, n);
        let s0 = self.cum_s[idx - 1];
        let s1 = self.cum_s[idx];
        let frac = if (s1 - s0).abs() > 1e-15 {
            ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ((idx - 1) as f64 + frac) / n as f64
    }

    /// If point `p` lies within `tol` of the curve polyline, return its normalized arc parameter `u in (0, 1)`.
    fn project_if_on_curve(&self, p: [f64; 2], tol: f64) -> Option<f64> {
        if self.total_len < 1e-12 {
            return None;
        }
        let mut best_d = tol;
        let mut best_s = None;
        for i in 0..(self.pts.len() - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let d = point_to_segment_dist_f64(p, a, b);
            if d < best_d {
                let vx = b[0] - a[0];
                let vy = b[1] - a[1];
                let len2 = vx * vx + vy * vy;
                let local_t = if len2 > 1e-24 {
                    (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let s = self.cum_s[i] + local_t * (self.cum_s[i + 1] - self.cum_s[i]);
                best_d = d;
                best_s = Some(s / self.total_len);
            }
        }
        best_s.filter(|&u| u > 1e-5 && u < 1.0 - 1e-5)
    }
}

/// Output of direct B-Rep adaptive sampling of `PanelSpecV2.curve_edges`.
pub struct SampledBrep {
    /// Sampled closed boundary polyline (consecutive distinct vertices, without duplicating closing point).
    pub outer_loop: Vec<[f64; 2]>,
    /// Named edge chains referencing indices into `outer_loop` (ordered from each edge's start to end).
    pub named_edge_loops: Vec<(String, Vec<usize>)>,
    /// Mapping from `CurveEdge.id` (and `CurveEdge.name`) to sampled point sequences for local refinement bands.
    pub edge_polylines: HashMap<String, Vec<[f64; 2]>>,
}

/// Decide whether `mesh_panel` should sample directly from `spec.curve_edges`.
pub fn should_use_brep_sampling(spec: &PanelSpecV2, base_h_m: f64) -> bool {
    if spec.curve_edges.is_empty() {
        return false;
    }
    if spec.outer_loop.is_empty() {
        return true;
    }
    // If any curve edge is non-linear (Bezier / Arc), always sample from the analytic B-Rep
    let has_curved = spec
        .curve_edges
        .iter()
        .any(|e| !matches!(e.curve, CurveSegmentKind::Line));
    if has_curved || !spec.notches.is_empty() {
        return true;
    }
    // If existing outer_loop is coarser than target particle distance, sample from B-Rep
    let n = spec.outer_loop.len();
    for i in 0..n {
        let a = spec.outer_loop[i];
        let b = spec.outer_loop[(i + 1) % n];
        let d = ((b[0] - a[0]) as f64).hypot((b[1] - a[1]) as f64);
        if d > 1.05 * base_h_m {
            return true;
        }
    }
    false
}

/// Order `curve_edges` into a closed loop if not already chained sequentially.
fn order_curve_edges(edges: &[CurveEdge]) -> Vec<&CurveEdge> {
    if edges.len() <= 1 {
        return edges.iter().collect();
    }
    let already_chained = (0..edges.len())
        .all(|i| edges[i].end_anchor == edges[(i + 1) % edges.len()].start_anchor);
    if already_chained {
        return edges.iter().collect();
    }
    let mut used = vec![false; edges.len()];
    let mut ordered = Vec::with_capacity(edges.len());
    used[0] = true;
    ordered.push(&edges[0]);
    for _ in 1..edges.len() {
        let cur_end = ordered.last().unwrap().end_anchor.as_str();
        if let Some(next_i) = (0..edges.len()).find(|&i| !used[i] && edges[i].start_anchor == cur_end) {
            used[next_i] = true;
            ordered.push(&edges[next_i]);
        } else {
            break;
        }
    }
    // Append any remaining edges in original order
    for (i, e) in edges.iter().enumerate() {
        if !used[i] {
            ordered.push(e);
        }
    }
    ordered
}

fn validate_curve_finite(panel: &str, curve: &CurveSegmentKind) -> Result<(), MeshError> {
    match *curve {
        CurveSegmentKind::Line => Ok(()),
        CurveSegmentKind::QuadraticBezier { ctrl } => {
            if !ctrl[0].is_finite() || !ctrl[1].is_finite() {
                return Err(MeshError::NonFinite {
                    panel: panel.to_string(),
                });
            }
            Ok(())
        }
        CurveSegmentKind::CubicBezier { ctrl1, ctrl2 } => {
            if !ctrl1[0].is_finite()
                || !ctrl1[1].is_finite()
                || !ctrl2[0].is_finite()
                || !ctrl2[1].is_finite()
            {
                return Err(MeshError::NonFinite {
                    panel: panel.to_string(),
                });
            }
            Ok(())
        }
        CurveSegmentKind::Arc { bulge } => {
            if !bulge.is_finite() {
                return Err(MeshError::NonFinite {
                    panel: panel.to_string(),
                });
            }
            Ok(())
        }
    }
}

/// Adaptively sample `spec.curve_edges` into a Sew Line boundary at spacing bounded by `base_h_m`
/// (and any edge-specific `local_refinements`), inserting exact `spec.notches` and internal-line
/// boundary intersection vertices.
pub fn sample_brep_boundary(
    spec: &PanelSpecV2,
    base_h_m: f64,
    pre_bands: &[RefinementBand],
    internal_pts: &[[f64; 2]],
) -> Result<SampledBrep, MeshError> {
    let mut anchor_map: HashMap<&str, [f64; 2]> = HashMap::with_capacity(spec.anchors.len());
    for a in &spec.anchors {
        if !a.pos[0].is_finite() || !a.pos[1].is_finite() {
            return Err(MeshError::NonFinite {
                panel: spec.id.clone(),
            });
        }
        anchor_map.insert(a.id.as_str(), [a.pos[0] as f64, a.pos[1] as f64]);
    }

    let ordered_edges = order_curve_edges(&spec.curve_edges);
    if ordered_edges.is_empty() {
        return Err(MeshError::DegenerateLoop {
            panel: spec.id.clone(),
        });
    }

    // Collect direct per-edge local refinement target_h overrides
    let mut edge_h_override: HashMap<&str, f64> = HashMap::new();
    for rf in &spec.local_refinements {
        let th = (rf.target_particle_distance_mm as f64 * 1e-3).max(0.001);
        edge_h_override
            .entry(rf.edge_or_line.as_str())
            .and_modify(|h| *h = h.min(th))
            .or_insert(th);
    }

    let mut outer_loop: Vec<[f64; 2]> = Vec::new();
    let mut named_edge_map: HashMap<String, Vec<usize>> = HashMap::new();
    let mut named_edge_order: Vec<String> = Vec::new();
    let mut edge_polylines: HashMap<String, Vec<[f64; 2]>> = HashMap::new();

    for (edge_idx, ce) in ordered_edges.iter().enumerate() {
        validate_curve_finite(&spec.id, &ce.curve)?;
        let &p0 = anchor_map
            .get(ce.start_anchor.as_str())
            .ok_or_else(|| MeshError::DegenerateLoop {
                panel: spec.id.clone(),
            })?;
        let &p1 = anchor_map
            .get(ce.end_anchor.as_str())
            .ok_or_else(|| MeshError::DegenerateLoop {
                panel: spec.id.clone(),
            })?;

        let lut = ArcLengthLut::build(p0, p1, &ce.curve, 256);
        let total_len = lut.total_len;
        if total_len < 1e-9 {
            continue;
        }

        // Direct target spacing for this curve edge
        let mut direct_h = base_h_m;
        if let Some(&h) = edge_h_override.get(ce.name.as_str()) {
            direct_h = direct_h.min(h);
        }
        if let Some(&h) = edge_h_override.get(ce.id.as_str()) {
            direct_h = direct_h.min(h);
        }

        // Mandatory arc-length anchor parameters u in [0, 1]
        let mut u_anchors: Vec<f64> = vec![0.0, 1.0];
        for n in &spec.notches {
            if n.edge == ce.name || n.edge == ce.id {
                let u = (n.u as f64).clamp(0.0, 1.0);
                u_anchors.push(u);
            }
        }
        for &ip in internal_pts {
            if let Some(u_ip) = lut.project_if_on_curve(ip, 2e-4) {
                u_anchors.push(u_ip);
            }
        }
        u_anchors.sort_by(|a, b| a.total_cmp(b));
        u_anchors.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

        // Sample each span [u0, u1] adaptively by both target spacing and curvature deviation
        let mut edge_pts: Vec<[f64; 2]> = Vec::new();
        for span in u_anchors.windows(2) {
            let u0 = span[0];
            let u1 = span[1];
            let span_len = (u1 - u0) * total_len;
            if span_len < 1e-9 {
                continue;
            }
            let mid_u = 0.5 * (u0 + u1);
            let mid_p = eval_curve_f64(p0, p1, &ce.curve, lut.t_for_u(mid_u));
            let seg_h = local_h_at(mid_p, base_h_m, pre_bands).min(direct_h);

            let mut divs = (span_len / seg_h).ceil().max(1.0) as usize;

            // Curvature / chord-sagitta check for non-linear curves
            if !matches!(ce.curve, CurveSegmentKind::Line) {
                let min_step = (0.35 * seg_h).max(0.001);
                let max_divs = ((span_len / min_step).floor().max(1.0) as usize).min(256);
                while divs < max_divs {
                    let mut max_dev = 0.0_f64;
                    for s in 0..divs {
                        let ua = u0 + (u1 - u0) * (s as f64 / divs as f64);
                        let ub = u0 + (u1 - u0) * ((s + 1) as f64 / divs as f64);
                        let um = 0.5 * (ua + ub);
                        let pa = eval_curve_f64(p0, p1, &ce.curve, lut.t_for_u(ua));
                        let pb = eval_curve_f64(p0, p1, &ce.curve, lut.t_for_u(ub));
                        let pm = eval_curve_f64(p0, p1, &ce.curve, lut.t_for_u(um));
                        let dev = point_to_segment_dist_f64(pm, pa, pb);
                        if dev > max_dev {
                            max_dev = dev;
                        }
                    }
                    if max_dev <= 0.04 * seg_h {
                        break;
                    }
                    divs = (divs * 2).min(max_divs);
                }
            }

            let start_s = usize::from(!edge_pts.is_empty());
            for s in start_s..=divs {
                let u = u0 + (u1 - u0) * (s as f64 / divs as f64);
                let pt = match ce.curve {
                    CurveSegmentKind::Line | CurveSegmentKind::Arc { .. } => {
                        eval_curve_f64(p0, p1, &ce.curve, u)
                    }
                    _ => eval_curve_f64(p0, p1, &ce.curve, lut.t_for_u(u)),
                };
                edge_pts.push(pt);
            }
        }

        if edge_pts.len() < 2 {
            edge_pts = vec![p0, p1];
        }

        edge_polylines
            .entry(ce.id.clone())
            .or_default()
            .extend(edge_pts.iter().copied());
        if ce.name != ce.id {
            edge_polylines
                .entry(ce.name.clone())
                .or_default()
                .extend(edge_pts.iter().copied());
        }

        let is_last_edge = edge_idx + 1 == ordered_edges.len();
        let mut chain_indices = Vec::with_capacity(edge_pts.len());

        for (pi, &pt) in edge_pts.iter().enumerate() {
            let idx = if pi == 0 && !outer_loop.is_empty() && dist_f64(*outer_loop.last().unwrap(), pt) < 1e-7 {
                outer_loop.len() - 1
            } else if is_last_edge
                && pi + 1 == edge_pts.len()
                && !outer_loop.is_empty()
                && dist_f64(outer_loop[0], pt) < 1e-7
            {
                0
            } else {
                let new_idx = outer_loop.len();
                outer_loop.push(pt);
                new_idx
            };
            if chain_indices.last().copied() != Some(idx) {
                chain_indices.push(idx);
            }
        }

        let key = if ce.name.is_empty() {
            ce.id.clone()
        } else {
            ce.name.clone()
        };
        if !named_edge_map.contains_key(&key) {
            named_edge_order.push(key.clone());
        }
        let entry = named_edge_map.entry(key).or_default();
        for vi in chain_indices {
            if entry.last().copied() != Some(vi) {
                entry.push(vi);
            }
        }
    }

    let named_edge_loops = named_edge_order
        .into_iter()
        .map(|name| {
            let chain = named_edge_map.remove(&name).unwrap_or_default();
            (name, chain)
        })
        .collect();

    Ok(SampledBrep {
        outer_loop,
        named_edge_loops,
        edge_polylines,
    })
}
