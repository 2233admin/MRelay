use garment_ir::{LocalZone, MeshMode, PanelSpecV2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum MeshError {
    #[error("non-finite coordinate in panel '{panel}'")]
    NonFinite { panel: String },
    #[error("outer loop of panel '{panel}' has fewer than 3 distinct vertices")]
    DegenerateLoop { panel: String },
    #[error("loop in panel '{panel}' is self-intersecting at edges ({e0}, {e1})")]
    SelfIntersecting { panel: String, e0: usize, e1: usize },
    #[error("hole {hole_idx} in panel '{panel}' lies outside or intersects the outer boundary")]
    HoleOutsideBoundary { panel: String, hole_idx: usize },
    #[error("holes {h0} and {h1} in panel '{panel}' overlap or intersect")]
    OverlappingHoles { panel: String, h0: usize, h1: usize },
    #[error("invalid particle distance {0} mm in panel '{1}'")]
    InvalidParticleDistance(f32, String),
    #[error("triangulation failed for panel '{panel}': {reason}")]
    TriangulationFailed { panel: String, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TriangleZoneMod {
    pub stretch_scale: f32,
    pub bend_scale: f32,
    pub thickness_scale: f32,
    pub shrinkage_warp: f32,
    pub shrinkage_weft: f32,
    pub solidify_strength: f32,
}

impl Default for TriangleZoneMod {
    fn default() -> Self {
        Self {
            stretch_scale: 1.0,
            bend_scale: 1.0,
            thickness_scale: 1.0,
            shrinkage_warp: 1.0,
            shrinkage_weft: 1.0,
            solidify_strength: 0.0,
        }
    }
}

/// Output 2D/3D-ready mesh for a single garment panel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelMesh {
    pub panel_id: String,
    pub fabric: String,
    pub layer: i32,
    pub grain_deg: f32,
    pub mesh_mode: MeshMode,
    /// 2D rest UV coordinates in meters.
    pub uv: Vec<[f32; 2]>,
    /// Initial 3D positions (defaults to `[u, v, 0.0]` before arrangement).
    pub pos_3d: Vec<[f32; 3]>,
    /// Counter-clockwise triangles indexing into `uv`/`pos_3d`.
    pub triangles: Vec<[u32; 3]>,
    /// Optional quad groupings (populated in `QuadAligned` mode for interior regular cells).
    pub quads: Vec<[u32; 4]>,
    /// Per-triangle local crafting modifiers from `LocalZone`s.
    pub tri_zone_mods: Vec<TriangleZoneMod>,
    /// Ordered vertex chains for each named boundary edge.
    pub named_edge_verts: HashMap<String, Vec<u32>>,
    /// Ordered vertex chains for each internal line.
    pub internal_line_verts: HashMap<String, Vec<u32>>,
    /// Number of interior holes meshed.
    pub hole_count: usize,
}

/// Compute minimum interior angle in degrees of triangle `(a, b, c)`.
pub fn triangle_min_angle_deg(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    let ab = ((b[0] - a[0]) as f64).hypot((b[1] - a[1]) as f64);
    let bc = ((c[0] - b[0]) as f64).hypot((c[1] - b[1]) as f64);
    let ca = ((a[0] - c[0]) as f64).hypot((a[1] - c[1]) as f64);
    if ab < 1e-12 || bc < 1e-12 || ca < 1e-12 {
        return 0.0;
    }
    let ang_a = ((ab * ab + ca * ca - bc * bc) / (2.0 * ab * ca)).clamp(-1.0, 1.0).acos();
    let ang_b = ((ab * ab + bc * bc - ca * ca) / (2.0 * ab * bc)).clamp(-1.0, 1.0).acos();
    let ang_c = ((bc * bc + ca * ca - ab * ab) / (2.0 * bc * ca)).clamp(-1.0, 1.0).acos();
    ang_a.min(ang_b).min(ang_c).to_degrees() as f32
}

impl PanelMesh {
    /// Compute Euler characteristic `V - E + F`. For a connected planar mesh with `h` holes, equals `1 - h`.
    pub fn euler_characteristic(&self) -> isize {
        let mut edges: HashSet<(u32, u32)> = HashSet::with_capacity(self.triangles.len() * 2);
        let mut used_verts: HashSet<u32> = HashSet::with_capacity(self.uv.len());
        for &[a, b, c] in &self.triangles {
            used_verts.insert(a);
            used_verts.insert(b);
            used_verts.insert(c);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edges.insert(key);
            }
        }
        used_verts.len() as isize - edges.len() as isize + self.triangles.len() as isize
    }

    /// Count triangles with zero or negative signed UV area.
    pub fn inverted_triangle_count(&self) -> usize {
        self.triangles
            .iter()
            .filter(|&&[a, b, c]| {
                let pa = self.uv[a as usize];
                let pb = self.uv[b as usize];
                let pc = self.uv[c as usize];
                orient2d(pa, pb, pc) <= 1e-12
            })
            .count()
    }

    /// Minimum interior triangle angle across the entire panel in degrees.
    pub fn min_angle_deg(&self) -> f32 {
        self.triangles
            .iter()
            .map(|&[a, b, c]| triangle_min_angle_deg(self.uv[a as usize], self.uv[b as usize], self.uv[c as usize]))
            .fold(180.0_f32, f32::min)
    }

    /// Count sliver triangles whose minimum interior angle falls below `threshold_deg`.
    pub fn sliver_count(&self, threshold_deg: f32) -> usize {
        self.triangles
            .iter()
            .filter(|&&[a, b, c]| {
                triangle_min_angle_deg(self.uv[a as usize], self.uv[b as usize], self.uv[c as usize]) < threshold_deg
            })
            .count()
    }
}

#[inline]
pub fn orient2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f64 {
    let ax = a[0] as f64;
    let ay = a[1] as f64;
    let bx = b[0] as f64;
    let by = b[1] as f64;
    let cx = c[0] as f64;
    let cy = c[1] as f64;
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f64 {
    let dx = (a[0] - b[0]) as f64;
    let dy = (a[1] - b[1]) as f64;
    dx * dx + dy * dy
}

#[inline]
fn dist(a: [f32; 2], b: [f32; 2]) -> f64 {
    dist2(a, b).sqrt()
}

pub fn signed_area(loop_pts: &[[f32; 2]]) -> f64 {
    let n = loop_pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        sum += (a[0] as f64) * (b[1] as f64) - (b[0] as f64) * (a[1] as f64);
    }
    0.5 * sum
}

pub fn point_in_polygon(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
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
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f64 {
    let px = p[0] as f64;
    let py = p[1] as f64;
    let ax = a[0] as f64;
    let ay = a[1] as f64;
    let bx = b[0] as f64;
    let by = b[1] as f64;
    let vx = bx - ax;
    let vy = by - ay;
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-24 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * vx + (py - ay) * vy) / len2).clamp(0.0, 1.0);
    let qx = ax + t * vx;
    let qy = ay + t * vy;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

/// Proper segment intersection test (excludes touching at shared endpoints when `strict = true`).
pub fn segments_intersect(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2], strict: bool) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    let eps = 1e-11;
    if strict {
        (o1 * o2 < -eps * eps) && (o3 * o4 < -eps * eps)
    } else {
        if (o1 > eps && o2 < -eps || o1 < -eps && o2 > eps)
            && (o3 > eps && o4 < -eps || o3 < -eps && o4 > eps)
        {
            return true;
        }
        let on_seg = |p: [f32; 2], q: [f32; 2], r: [f32; 2]| -> bool {
            let rx = r[0] as f64;
            let ry = r[1] as f64;
            rx <= (p[0].max(q[0]) as f64 + 1e-9)
                && rx >= (p[0].min(q[0]) as f64 - 1e-9)
                && ry <= (p[1].max(q[1]) as f64 + 1e-9)
                && ry >= (p[1].min(q[1]) as f64 - 1e-9)
        };
        (o1.abs() <= eps && on_seg(a, b, c))
            || (o2.abs() <= eps && on_seg(a, b, d))
            || (o3.abs() <= eps && on_seg(c, d, a))
            || (o4.abs() <= eps && on_seg(c, d, b))
    }
}

fn check_loop_valid(panel: &str, pts: &[[f32; 2]]) -> Result<(), MeshError> {
    if pts.len() < 3 {
        return Err(MeshError::DegenerateLoop {
            panel: panel.to_string(),
        });
    }
    for &p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(MeshError::NonFinite {
                panel: panel.to_string(),
            });
        }
    }
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        if dist(a, b) < 1e-8 {
            return Err(MeshError::DegenerateLoop {
                panel: panel.to_string(),
            });
        }
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segments_intersect(a, b, c, d, false) {
                return Err(MeshError::SelfIntersecting {
                    panel: panel.to_string(),
                    e0: i,
                    e1: j,
                });
            }
        }
    }
    if signed_area(pts).abs() < 1e-10 {
        return Err(MeshError::DegenerateLoop {
            panel: panel.to_string(),
        });
    }
    Ok(())
}

/// Evaluate cubic Bezier polyline with `samples` subdivisions.
pub fn sample_cubic_bezier(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], samples: usize) -> Vec<[f32; 2]> {
    let steps = samples.max(2);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let u = 1.0 - t;
        let x = u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0];
        let y = u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1];
        out.push([x, y]);
    }
    out
}

/// Validate panel 2D loops (outer loop, holes, zones) before meshing.
pub fn validate_panel_2d(spec: &PanelSpecV2) -> Result<(), MeshError> {
    if !spec.particle_distance_mm.is_finite() || spec.particle_distance_mm < 1.0 || spec.particle_distance_mm > 500.0 {
        return Err(MeshError::InvalidParticleDistance(
            spec.particle_distance_mm,
            spec.id.clone(),
        ));
    }
    check_loop_valid(&spec.id, &spec.outer_loop)?;

    for (h_idx, hole) in spec.holes.iter().enumerate() {
        check_loop_valid(&spec.id, hole)?;
        for &p in hole {
            if !point_in_polygon(p, &spec.outer_loop) {
                return Err(MeshError::HoleOutsideBoundary {
                    panel: spec.id.clone(),
                    hole_idx: h_idx,
                });
            }
        }
        // Check hole edges do not intersect outer edges
        let no = spec.outer_loop.len();
        let nh = hole.len();
        for i in 0..no {
            for j in 0..nh {
                if segments_intersect(
                    spec.outer_loop[i],
                    spec.outer_loop[(i + 1) % no],
                    hole[j],
                    hole[(j + 1) % nh],
                    false,
                ) {
                    return Err(MeshError::HoleOutsideBoundary {
                        panel: spec.id.clone(),
                        hole_idx: h_idx,
                    });
                }
            }
        }
    }
    for h0 in 0..spec.holes.len() {
        for h1 in (h0 + 1)..spec.holes.len() {
            let a = &spec.holes[h0];
            let b = &spec.holes[h1];
            if point_in_polygon(a[0], b) || point_in_polygon(b[0], a) {
                return Err(MeshError::OverlappingHoles {
                    panel: spec.id.clone(),
                    h0,
                    h1,
                });
            }
            for i in 0..a.len() {
                for j in 0..b.len() {
                    if segments_intersect(
                        a[i],
                        a[(i + 1) % a.len()],
                        b[j],
                        b[(j + 1) % b.len()],
                        false,
                    ) {
                        return Err(MeshError::OverlappingHoles {
                            panel: spec.id.clone(),
                            h0,
                            h1,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn in_circumcircle(a: [f32; 2], b: [f32; 2], c: [f32; 2], p: [f32; 2]) -> bool {
    let ax = a[0] as f64 - p[0] as f64;
    let ay = a[1] as f64 - p[1] as f64;
    let bx = b[0] as f64 - p[0] as f64;
    let by = b[1] as f64 - p[1] as f64;
    let cx = c[0] as f64 - p[0] as f64;
    let cy = c[1] as f64 - p[1] as f64;

    let det = (ax * ax + ay * ay) * (bx * cy - by * cx)
        - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx);
    let orient = orient2d(a, b, c);
    if orient >= 0.0 {
        det > 1e-12
    } else {
        det < -1e-12
    }
}

/// Bowyer-Watson Delaunay triangulation in f64 precision.
fn delaunay_bowyer_watson(points: &[[f32; 2]]) -> Vec<[usize; 3]> {
    if points.len() < 3 {
        return Vec::new();
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &p in points {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1e-3);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    let n = points.len();
    let mut all_pts = Vec::with_capacity(n + 3);
    all_pts.extend_from_slice(points);
    all_pts.push([cx - 20.0 * span, cy - 10.0 * span]);
    all_pts.push([cx + 20.0 * span, cy - 10.0 * span]);
    all_pts.push([cx, cy + 25.0 * span]);

    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];

    for pi in 0..n {
        let p = all_pts[pi];
        let mut bad = Vec::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            if in_circumcircle(all_pts[a], all_pts[b], all_pts[c], p) {
                bad.push(ti);
            }
        }
        let mut edge_count: HashMap<(usize, usize), usize> = HashMap::new();
        let mut directed_edges: Vec<(usize, usize)> = Vec::new();
        for &ti in &bad {
            let [a, b, c] = tris[ti];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_count.entry(key).or_insert(0) += 1;
                directed_edges.push((u, v));
            }
        }
        let bad_set: HashSet<usize> = bad.into_iter().collect();
        let mut next_tris = Vec::with_capacity(tris.len() + 2);
        for (ti, t) in tris.into_iter().enumerate() {
            if !bad_set.contains(&ti) {
                next_tris.push(t);
            }
        }
        for (u, v) in directed_edges {
            let key = if u < v { (u, v) } else { (v, u) };
            if edge_count[&key] == 1 {
                if orient2d(all_pts[u], all_pts[v], p) >= 0.0 {
                    next_tris.push([u, v, pi]);
                } else {
                    next_tris.push([v, u, pi]);
                }
            }
        }
        tris = next_tris;
    }

    tris.retain(|&[a, b, c]| a < n && b < n && c < n);
    tris
}

fn has_edge(tris: &[[usize; 3]], u: usize, v: usize) -> bool {
    tris.iter().any(|&[a, b, c]| {
        (a == u && b == v)
            || (b == u && a == v)
            || (b == u && c == v)
            || (c == u && b == v)
            || (c == u && a == v)
            || (a == u && c == v)
    })
}

/// Triangulate a simple polygon cavity via ear-clipping (used during constrained edge enforcement).
fn ear_clip_cavity(points: &[[f32; 2]], poly: &[usize]) -> Vec<[usize; 3]> {
    let mut ring: Vec<usize> = poly.to_vec();
    if ring.len() < 3 {
        return Vec::new();
    }
    // Ensure CCW orientation of cavity ring
    let area: f64 = (0..ring.len())
        .map(|i| {
            let a = points[ring[i]];
            let b = points[ring[(i + 1) % ring.len()]];
            (a[0] as f64) * (b[1] as f64) - (b[0] as f64) * (a[1] as f64)
        })
        .sum();
    if area < 0.0 {
        ring.reverse();
    }
    let mut out = Vec::with_capacity(ring.len().saturating_sub(2));
    let mut guard = 0usize;
    while ring.len() > 3 && guard < ring.len() * ring.len() + 16 {
        guard += 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            if orient2d(points[prev], points[curr], points[next]) <= 1e-12 {
                continue;
            }
            let tri = [points[prev], points[curr], points[next]];
            let mut contains = false;
            for &v in &ring {
                if v == prev || v == curr || v == next {
                    continue;
                }
                if point_in_polygon(points[v], &tri) {
                    contains = true;
                    break;
                }
            }
            if !contains {
                out.push([prev, curr, next]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback: pick best positive-area ear
            if let Some(best_i) = (0..m).max_by(|&i, &j| {
                let oi = orient2d(
                    points[ring[(i + m - 1) % m]],
                    points[ring[i]],
                    points[ring[(i + 1) % m]],
                );
                let oj = orient2d(
                    points[ring[(j + m - 1) % m]],
                    points[ring[j]],
                    points[ring[(j + 1) % m]],
                );
                oi.partial_cmp(&oj).unwrap_or(std::cmp::Ordering::Equal)
            }) {
                let prev = ring[(best_i + m - 1) % m];
                let curr = ring[best_i];
                let next = ring[(best_i + 1) % m];
                if orient2d(points[prev], points[curr], points[next]) > 1e-12 {
                    out.push([prev, curr, next]);
                }
                ring.remove(best_i);
            } else {
                break;
            }
        }
    }
    if ring.len() == 3 && orient2d(points[ring[0]], points[ring[1]], points[ring[2]]) > 1e-12 {
        out.push([ring[0], ring[1], ring[2]]);
    }
    out
}

/// Enforce constrained segments `(u, v)` into the triangulation by cavity re-triangulation.
fn enforce_constrained_edges(points: &[[f32; 2]], tris: &mut Vec<[usize; 3]>, constraints: &[(usize, usize)]) {
    for &(u, v) in constraints {
        if u == v || has_edge(tris, u, v) {
            continue;
        }
        let pu = points[u];
        let pv = points[v];
        // Find triangles whose edges strictly intersect segment (u, v)
        let mut crossing: Vec<usize> = Vec::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            if a == u || b == u || c == u || a == v || b == v || c == v {
                // Check opposite edge
                let opp = if a == u || a == v {
                    (b, c)
                } else if b == u || b == v {
                    (c, a)
                } else {
                    (a, b)
                };
                if opp.0 != u && opp.0 != v && opp.1 != u && opp.1 != v
                    && segments_intersect(pu, pv, points[opp.0], points[opp.1], true)
                {
                    crossing.push(ti);
                }
            } else if segments_intersect(pu, pv, points[a], points[b], true)
                || segments_intersect(pu, pv, points[b], points[c], true)
                || segments_intersect(pu, pv, points[c], points[a], true)
            {
                crossing.push(ti);
            }
        }
        if crossing.is_empty() {
            continue;
        }
        // Build boundary of the crossing cavity
        let mut edge_cnt: HashMap<(usize, usize), usize> = HashMap::new();
        let mut dir_edges: Vec<(usize, usize)> = Vec::new();
        for &ti in &crossing {
            let [a, b, c] = tris[ti];
            for (e0, e1) in [(a, b), (b, c), (c, a)] {
                let k = if e0 < e1 { (e0, e1) } else { (e1, e0) };
                *edge_cnt.entry(k).or_insert(0) += 1;
                dir_edges.push((e0, e1));
            }
        }
        let mut next_map: HashMap<usize, usize> = HashMap::new();
        for (e0, e1) in dir_edges {
            let k = if e0 < e1 { (e0, e1) } else { (e1, e0) };
            if edge_cnt[&k] == 1 {
                next_map.insert(e0, e1);
            }
        }
        if !next_map.contains_key(&u) || !next_map.contains_key(&v) {
            continue;
        }
        // Walk upper chain u -> ... -> v and lower chain v -> ... -> u
        let mut upper = vec![u];
        let mut cur = u;
        let mut ok = true;
        for _ in 0..=next_map.len() {
            if let Some(&nx) = next_map.get(&cur) {
                upper.push(nx);
                cur = nx;
                if cur == v {
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || *upper.last().unwrap_or(&usize::MAX) != v {
            continue;
        }
        let mut lower = vec![v];
        cur = v;
        for _ in 0..=next_map.len() {
            if let Some(&nx) = next_map.get(&cur) {
                lower.push(nx);
                cur = nx;
                if cur == u {
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || *lower.last().unwrap_or(&usize::MAX) != u {
            continue;
        }

        let cross_set: HashSet<usize> = crossing.into_iter().collect();
        let mut next_tris = Vec::with_capacity(tris.len());
        for (ti, t) in tris.iter().copied().enumerate() {
            if !cross_set.contains(&ti) {
                next_tris.push(t);
            }
        }
        next_tris.extend(ear_clip_cavity(points, &upper));
        next_tris.extend(ear_clip_cavity(points, &lower));
        *tris = next_tris;
    }
}

/// Evaluate local target spacing `h(p)` in meters considering local refinements along edges/lines.
fn local_spacing_m(
    p: [f32; 2],
    base_h_m: f64,
    refinement_segs: &[([f32; 2], [f32; 2], f64, f64)],
) -> f64 {
    let mut h = base_h_m;
    for &(a, b, target_h, band_w) in refinement_segs {
        let d = point_to_segment_dist(p, a, b);
        if d < band_w {
            let t = (d / band_w).clamp(0.0, 1.0);
            let blended = target_h + (base_h_m - target_h) * t;
            h = h.min(blended);
        }
    }
    h.max(0.001)
}

/// Compute per-triangle `LocalZoneMod` by testing triangle centroid against panel crafting zones.
fn eval_zone_mod(centroid: [f32; 2], zones: &[LocalZone]) -> TriangleZoneMod {
    let mut m = TriangleZoneMod::default();
    for z in zones {
        if z.polygon_2d.len() >= 3 && point_in_polygon(centroid, &z.polygon_2d) {
            m.stretch_scale *= z.stretch_scale;
            m.bend_scale *= z.bend_scale;
            m.thickness_scale *= z.thickness_scale;
            m.shrinkage_warp *= z.shrinkage_warp * 0.01;
            m.shrinkage_weft *= z.shrinkage_weft * 0.01;
            m.solidify_strength = m.solidify_strength.max(z.solidify_strength.clamp(0.0, 1.0));
        }
    }
    m
}

/// Headless 2D pattern mesher supporting holes, local seam/shirring refinement,
/// grain-aligned quad/tri modes, and local Bond/Skive/Steam/Solidify zones.
pub fn mesh_panel(spec: &PanelSpecV2) -> Result<PanelMesh, MeshError> {
    validate_panel_2d(spec)?;

    let mut outer = spec.outer_loop.clone();
    let outer_reversed = signed_area(&outer) < 0.0;
    if outer_reversed {
        outer.reverse();
    }
    let mut holes: Vec<Vec<[f32; 2]>> = spec
        .holes
        .iter()
        .map(|h| {
            let mut hc = h.clone();
            if signed_area(&hc) > 0.0 {
                hc.reverse();
            }
            hc
        })
        .collect();

    let base_h_m = (spec.particle_distance_mm as f64) * 1e-3;

    // Collect local refinement segments in meters
    let mut refinement_segs: Vec<([f32; 2], [f32; 2], f64, f64)> = Vec::new();
    for rf in &spec.local_refinements {
        let target_h = (rf.target_particle_distance_mm as f64 * 1e-3).max(0.001);
        let band_w = (rf.band_width_mm as f64 * 1e-3).max(target_h);
        if let Some(ne) = spec.named_edges.iter().find(|e| e.name == rf.edge_or_line) {
            for w in ne.vertex_indices.windows(2) {
                let a = spec.outer_loop[w[0]];
                let b = spec.outer_loop[w[1]];
                refinement_segs.push((a, b, target_h, band_w));
            }
        }
        if let Some(il) = spec.internal_lines.iter().find(|l| l.id == rf.edge_or_line) {
            for w in il.points_2d.windows(2) {
                refinement_segs.push((w[0], w[1], target_h, band_w));
            }
        }
    }

    let mut points: Vec<[f32; 2]> = Vec::new();
    let mut constrained_edges: Vec<(usize, usize)> = Vec::new();
    let mut boundary_vert_set: HashSet<usize> = HashSet::new();

    // Helper to add or merge close vertex
    let add_pt = |pts: &mut Vec<[f32; 2]>, p: [f32; 2]| -> usize {
        for (i, &q) in pts.iter().enumerate() {
            if dist2(p, q) < 1e-12 {
                return i;
            }
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    // Collect all internal-line endpoints so boundary segments split conformally where fold/pleat lines meet the perimeter
    let internal_pts: Vec<[f32; 2]> = spec
        .internal_lines
        .iter()
        .flat_map(|il| il.points_2d.iter().copied())
        .collect();

    // 1. Subdivide outer boundary and track original outer vertex -> subdivided segments
    let n_outer = outer.len();
    let mut outer_edge_chains: Vec<Vec<usize>> = Vec::with_capacity(n_outer);
    let mut orig_to_mesh_idx: Vec<usize> = vec![0; n_outer];
    for i in 0..n_outer {
        let a = outer[i];
        let b = outer[(i + 1) % n_outer];
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let seg_h = local_spacing_m(mid, base_h_m, &refinement_segs);
        let len = dist(a, b);

        // Find any internal-line vertices lying directly on segment (a, b) and use them as exact split anchors
        let mut anchors: Vec<f64> = vec![0.0, 1.0];
        if len > 1e-6 {
            let dx = b[0] as f64 - a[0] as f64;
            let dy = b[1] as f64 - a[1] as f64;
            let len2 = dx * dx + dy * dy;
            for &ip in &internal_pts {
                if point_to_segment_dist(ip, a, b) < 1e-4 {
                    let t = ((ip[0] as f64 - a[0] as f64) * dx + (ip[1] as f64 - a[1] as f64) * dy) / len2;
                    if t > 1e-4 && t < 1.0 - 1e-4 {
                        anchors.push(t);
                    }
                }
            }
            anchors.sort_by(|x, y| x.total_cmp(y));
            anchors.dedup_by(|x, y| (*x - *y).abs() < 1e-4);
        }

        let mut chain = Vec::new();
        for span in anchors.windows(2) {
            let t0 = span[0];
            let t1 = span[1];
            let sub_len = len * (t1 - t0);
            let divs = (sub_len / seg_h).ceil().max(1.0) as usize;
            let start_s = usize::from(!chain.is_empty());
            for s in start_s..=divs {
                let t = (t0 + (t1 - t0) * (s as f64 / divs as f64)) as f32;
                let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                let vi = add_pt(&mut points, p);
                boundary_vert_set.insert(vi);
                chain.push(vi);
            }
        }
        orig_to_mesh_idx[i] = chain[0];
        for w in chain.windows(2) {
            constrained_edges.push((w[0], w[1]));
        }
        outer_edge_chains.push(chain);
    }

    // Build named edge vertex chains
    let mut named_edge_verts: HashMap<String, Vec<u32>> = HashMap::new();
    for ne in &spec.named_edges {
        let mut verts: Vec<u32> = Vec::new();
        for w in ne.vertex_indices.windows(2) {
            let idx0 = if outer_reversed { n_outer - 1 - w[0] } else { w[0] };
            let idx1 = if outer_reversed { n_outer - 1 - w[1] } else { w[1] };
            if (idx0 + 1) % n_outer == idx1 {
                for &vi in &outer_edge_chains[idx0] {
                    if verts.last().copied() != Some(vi as u32) {
                        verts.push(vi as u32);
                    }
                }
            } else if (idx1 + 1) % n_outer == idx0 {
                for &vi in outer_edge_chains[idx1].iter().rev() {
                    if verts.last().copied() != Some(vi as u32) {
                        verts.push(vi as u32);
                    }
                }
            }
        }
        named_edge_verts.insert(ne.name.clone(), verts);
    }

    // 2. Subdivide hole boundaries
    for hole in &mut holes {
        let nh = hole.len();
        for i in 0..nh {
            let a = hole[i];
            let b = hole[(i + 1) % nh];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let seg_h = local_spacing_m(mid, base_h_m, &refinement_segs);
            let divs = (dist(a, b) / seg_h).ceil().max(1.0) as usize;
            let mut prev = add_pt(&mut points, a);
            boundary_vert_set.insert(prev);
            for s in 1..=divs {
                let t = s as f32 / divs as f32;
                let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                let cur = add_pt(&mut points, p);
                boundary_vert_set.insert(cur);
                constrained_edges.push((prev, cur));
                prev = cur;
            }
        }
    }

    // 3. Subdivide internal lines strictly inside domain
    let mut internal_line_verts: HashMap<String, Vec<u32>> = HashMap::new();
    for il in &spec.internal_lines {
        let mut chain_u32: Vec<u32> = Vec::new();
        for w in il.points_2d.windows(2) {
            let a = w[0];
            let b = w[1];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let seg_h = local_spacing_m(mid, base_h_m, &refinement_segs);
            let divs = (dist(a, b) / seg_h).ceil().max(1.0) as usize;
            let mut prev = add_pt(&mut points, a);
            boundary_vert_set.insert(prev);
            if chain_u32.last().copied() != Some(prev as u32) {
                chain_u32.push(prev as u32);
            }
            for s in 1..=divs {
                let t = s as f32 / divs as f32;
                let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                let cur = add_pt(&mut points, p);
                boundary_vert_set.insert(cur);
                constrained_edges.push((prev, cur));
                if chain_u32.last().copied() != Some(cur as u32) {
                    chain_u32.push(cur as u32);
                }
                prev = cur;
            }
        }
        internal_line_verts.insert(il.id.clone(), chain_u32);
    }

    // Helper: distance to all constrained boundary/hole/internal segments
    let all_boundary_segs: Vec<([f32; 2], [f32; 2])> = constrained_edges
        .iter()
        .map(|&(u, v)| (points[u], points[v]))
        .collect();

    let in_domain = |p: [f32; 2]| -> bool {
        point_in_polygon(p, &outer) && !holes.iter().any(|h| point_in_polygon(p, h))
    };

    let min_dist_to_boundaries = |p: [f32; 2]| -> f64 {
        all_boundary_segs
            .iter()
            .map(|&(a, b)| point_to_segment_dist(p, a, b))
            .fold(f64::INFINITY, f64::min)
    };

    // 4. Generate grain-aligned interior Steiner points (with local refinement & optional Quad grid)
    let grain_rad = (spec.grain_deg as f64).to_radians();
    let cos_g = grain_rad.cos();
    let sin_g = grain_rad.sin();
    let to_grain = |p: [f32; 2]| -> [f64; 2] {
        let x = p[0] as f64;
        let y = p[1] as f64;
        [x * cos_g + y * sin_g, -x * sin_g + y * cos_g]
    };
    let from_grain = |g: [f64; 2]| -> [f32; 2] {
        [
            (g[0] * cos_g - g[1] * sin_g) as f32,
            (g[0] * sin_g + g[1] * cos_g) as f32,
        ]
    };

    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &p in &outer {
        let g = to_grain(p);
        min_u = min_u.min(g[0]);
        min_v = min_v.min(g[1]);
        max_u = max_u.max(g[0]);
        max_v = max_v.max(g[1]);
    }

    let mut quad_grid_idx: HashMap<(i32, i32), usize> = HashMap::new();
    let mut quads: Vec<[u32; 4]> = Vec::new();

    // Base grid aligned with fabric grain
    let nu = ((max_u - min_u) / base_h_m).ceil().max(1.0) as i32;
    let nv = ((max_v - min_v) / base_h_m).ceil().max(1.0) as i32;
    let clearance = if spec.mesh_mode == MeshMode::QuadAligned { 0.35 } else { 0.45 };

    for iv in 1..nv {
        for iu in 1..nu {
            let gu = min_u + (iu as f64) * base_h_m;
            let gv = min_v + (iv as f64) * base_h_m;
            let p = from_grain([gu, gv]);
            if in_domain(p) {
                let lh = local_spacing_m(p, base_h_m, &refinement_segs);
                if min_dist_to_boundaries(p) > clearance * lh {
                    let vi = add_pt(&mut points, p);
                    if spec.mesh_mode == MeshMode::QuadAligned {
                        quad_grid_idx.insert((iu, iv), vi);
                    }
                }
            }
        }
    }

    // Add extra fine Steiner points inside local refinement bands
    for &(a, b, target_h, band_w) in &refinement_segs {
        if target_h >= 0.85 * base_h_m {
            continue;
        }
        let rmin_x = a[0].min(b[0]) as f64 - band_w;
        let rmax_x = a[0].max(b[0]) as f64 + band_w;
        let rmin_y = a[1].min(b[1]) as f64 - band_w;
        let rmax_y = a[1].max(b[1]) as f64 + band_w;
        let rnx = ((rmax_x - rmin_x) / target_h).ceil().max(1.0) as usize;
        let rny = ((rmax_y - rmin_y) / target_h).ceil().max(1.0) as usize;
        for iy in 0..=rny {
            for ix in 0..=rnx {
                let p = [
                    (rmin_x + ix as f64 * target_h) as f32,
                    (rmin_y + iy as f64 * target_h) as f32,
                ];
                if point_to_segment_dist(p, a, b) < band_w && in_domain(p) {
                    let min_existing = points.iter().map(|&q| dist(p, q)).fold(f64::INFINITY, f64::min);
                    if min_existing > 0.65 * target_h && min_dist_to_boundaries(p) > 0.45 * target_h {
                        points.push(p);
                    }
                }
            }
        }
    }

    // If QuadAligned mode, record clean interior quad cells and constrain their edges
    if spec.mesh_mode == MeshMode::QuadAligned {
        for iv in 1..nv {
            for iu in 1..nu {
                if let (Some(&v00), Some(&v10), Some(&v11), Some(&v01)) = (
                    quad_grid_idx.get(&(iu, iv)),
                    quad_grid_idx.get(&(iu + 1, iv)),
                    quad_grid_idx.get(&(iu + 1, iv + 1)),
                    quad_grid_idx.get(&(iu, iv + 1)),
                ) {
                    let c = [
                        0.25 * (points[v00][0] + points[v10][0] + points[v11][0] + points[v01][0]),
                        0.25 * (points[v00][1] + points[v10][1] + points[v11][1] + points[v01][1]),
                    ];
                    if in_domain(c) {
                        quads.push([v00 as u32, v10 as u32, v11 as u32, v01 as u32]);
                    }
                }
            }
        }
    }

    // 5. Run Bowyer-Watson Delaunay + Constrained Edge Enforcement
    let mut tris = delaunay_bowyer_watson(&points);
    enforce_constrained_edges(&points, &mut tris, &constrained_edges);

    // 6. Filter triangles strictly inside domain (inside outer, outside all holes)
    tris.retain(|&[a, b, c]| {
        let centroid = [
            (points[a][0] + points[b][0] + points[c][0]) / 3.0,
            (points[a][1] + points[b][1] + points[c][1]) / 3.0,
        ];
        in_domain(centroid) && orient2d(points[a], points[b], points[c]).abs() > 1e-12
    });
    for t in &mut tris {
        if orient2d(points[t[0]], points[t[1]], points[t[2]]) < 0.0 {
            t.swap(1, 2);
        }
    }
    if tris.is_empty() {
        return Err(MeshError::TriangulationFailed {
            panel: spec.id.clone(),
            reason: "no interior triangles produced".into(),
        });
    }

    // 6b. Lawson Constrained Delaunay edge flips on all unconstrained interior edges
    // (maximizes minimum interior triangle angle and eliminates post-ear-clipping slivers).
    let constrained_set: HashSet<(usize, usize)> = constrained_edges
        .iter()
        .map(|&(u, v)| if u < v { (u, v) } else { (v, u) })
        .collect();
    lawson_delaunay_flip(&points, &mut tris, &constrained_set, 8);

    // 7. Area-preserving & min-angle-improving Laplacian smoothing for interior vertices (Tri mode)
    if spec.mesh_mode == MeshMode::Tri {
        let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); points.len()];
        let mut neighbors: Vec<HashSet<usize>> = vec![HashSet::new(); points.len()];
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            vert_tris[a].push(ti);
            vert_tris[b].push(ti);
            vert_tris[c].push(ti);
            neighbors[a].insert(b);
            neighbors[a].insert(c);
            neighbors[b].insert(a);
            neighbors[b].insert(c);
            neighbors[c].insert(a);
            neighbors[c].insert(b);
        }
        for _ in 0..5 {
            for vi in 0..points.len() {
                if boundary_vert_set.contains(&vi) || neighbors[vi].is_empty() {
                    continue;
                }
                let mut sx = 0.0_f32;
                let mut sy = 0.0_f32;
                for &nb in &neighbors[vi] {
                    sx += points[nb][0];
                    sy += points[nb][1];
                }
                let cnt = neighbors[vi].len() as f32;
                let cand = [
                    0.4 * points[vi][0] + 0.6 * (sx / cnt),
                    0.4 * points[vi][1] + 0.6 * (sy / cnt),
                ];
                let old = points[vi];
                let old_min_ang = vert_tris[vi]
                    .iter()
                    .map(|&ti| triangle_min_angle_deg(points[tris[ti][0]], points[tris[ti][1]], points[tris[ti][2]]))
                    .fold(180.0_f32, f32::min);
                points[vi] = cand;
                let ok = vert_tris[vi]
                    .iter()
                    .all(|&ti| orient2d(points[tris[ti][0]], points[tris[ti][1]], points[tris[ti][2]]) > 1e-11);
                let new_min_ang = if ok {
                    vert_tris[vi]
                        .iter()
                        .map(|&ti| triangle_min_angle_deg(points[tris[ti][0]], points[tris[ti][1]], points[tris[ti][2]]))
                        .fold(180.0_f32, f32::min)
                } else {
                    -1.0
                };
                if !ok || new_min_ang + 0.25 < old_min_ang {
                    points[vi] = old;
                }
            }
        }
        // Final Lawson flip pass after smoothing to lock in optimal Delaunay quality
        lawson_delaunay_flip(&points, &mut tris, &constrained_set, 4);
    }

    let triangles_u32: Vec<[u32; 3]> = tris
        .iter()
        .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
        .collect();
    let tri_zone_mods: Vec<TriangleZoneMod> = tris
        .iter()
        .map(|&[a, b, c]| {
            let centroid = [
                (points[a][0] + points[b][0] + points[c][0]) / 3.0,
                (points[a][1] + points[b][1] + points[c][1]) / 3.0,
            ];
            eval_zone_mod(centroid, &spec.zones)
        })
        .collect();
    let pos_3d: Vec<[f32; 3]> = points.iter().map(|&[u, v]| [u, v, 0.0]).collect();

    Ok(PanelMesh {
        panel_id: spec.id.clone(),
        fabric: spec.fabric.clone(),
        layer: spec.layer,
        grain_deg: spec.grain_deg,
        mesh_mode: spec.mesh_mode,
        uv: points,
        pos_3d,
        triangles: triangles_u32,
        quads,
        tri_zone_mods,
        named_edge_verts,
        internal_line_verts,
        hole_count: holes.len(),
    })
}

/// Lawson iterative Constrained Delaunay edge flipping over all unconstrained shared interior edges.
/// Flips diagonal `(u, v)` to `(op0, op1)` whenever the quad is strictly convex and flipping
/// strictly increases the minimum interior angle of the two adjacent triangles.
fn lawson_delaunay_flip(
    points: &[[f32; 2]],
    tris: &mut [[usize; 3]],
    constrained: &HashSet<(usize, usize)>,
    max_passes: usize,
) {
    for _ in 0..max_passes {
        let mut edge_adj: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::with_capacity(tris.len() * 2);
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                let k = if u < v { (u, v) } else { (v, u) };
                edge_adj.entry(k).or_default().push((ti, opp));
            }
        }
        let mut touched: HashSet<usize> = HashSet::new();
        let mut flipped = 0usize;
        for ((u, v), adj) in edge_adj {
            if constrained.contains(&(u, v)) || adj.len() != 2 {
                continue;
            }
            let (t0, op0) = adj[0];
            let (t1, op1) = adj[1];
            if touched.contains(&t0) || touched.contains(&t1) || op0 == op1 {
                continue;
            }
            let (pu, pv, p0, p1) = (points[u], points[v], points[op0], points[op1]);
            // Ensure quad (u, op0, v, op1) or (u, op1, v, op0) is strictly convex
            let (new_a, new_b) = if orient2d(p0, p1, pu) > 1e-11 && orient2d(p1, p0, pv) > 1e-11 {
                ([op0, op1, u], [op1, op0, v])
            } else if orient2d(p1, p0, pu) > 1e-11 && orient2d(p0, p1, pv) > 1e-11 {
                ([op1, op0, u], [op0, op1, v])
            } else {
                continue;
            };
            let old_min = triangle_min_angle_deg(pu, pv, p0).min(triangle_min_angle_deg(pu, pv, p1));
            let new_min = triangle_min_angle_deg(points[new_a[0]], points[new_a[1]], points[new_a[2]])
                .min(triangle_min_angle_deg(points[new_b[0]], points[new_b[1]], points[new_b[2]]));
            if new_min > old_min + 0.5 {
                tris[t0] = new_a;
                tris[t1] = new_b;
                touched.insert(t0);
                touched.insert(t1);
                flipped += 1;
            }
        }
        if flipped == 0 {
            break;
        }
    }
}

/// Mesh a batch of garment panels in parallel across all CPU threads via `rayon`.
pub fn mesh_panels_parallel(specs: &[PanelSpecV2]) -> Result<Vec<PanelMesh>, MeshError> {
    specs.par_iter().map(mesh_panel).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{LocalRefinement, LocalZoneKind, NamedEdge};

    fn rect_panel(id: &str, w: f32, h: f32, pd_mm: f32, mode: MeshMode) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: pd_mm,
            mesh_mode: mode,
            outer_loop: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
            named_edges: vec![
                NamedEdge { name: "bottom".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "right".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "top".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "left".into(), vertex_indices: vec![3, 0] },
            ],
            holes: vec![],
            internal_lines: vec![],
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
        }
    }

    #[test]
    fn concave_polygon_with_two_holes_and_zones_euler_exact() {
        let mut p = PanelSpecV2 {
            id: "bodice_cutout".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 25.0,
            mesh_mode: MeshMode::Tri,
            // Concave L/U-shaped outer bodice silhouette (meters)
            outer_loop: vec![
                [0.0, 0.0],
                [0.40, 0.0],
                [0.40, 0.50],
                [0.26, 0.50],
                [0.20, 0.42],
                [0.14, 0.50],
                [0.0, 0.50],
            ],
            named_edges: vec![],
            holes: vec![
                // Pocket cutout hole 1
                vec![[0.05, 0.10], [0.15, 0.10], [0.15, 0.22], [0.05, 0.22]],
                // Decorative cutout hole 2
                vec![[0.25, 0.15], [0.34, 0.15], [0.34, 0.28], [0.25, 0.28]],
            ],
            internal_lines: vec![],
            zones: vec![LocalZone {
                id: "placket_bond".into(),
                kind: LocalZoneKind::Bond,
                polygon_2d: vec![[0.16, 0.0], [0.24, 0.0], [0.24, 0.42], [0.16, 0.42]],
                stretch_scale: 2.5,
                bend_scale: 3.0,
                thickness_scale: 1.4,
                shrinkage_warp: 100.0,
                shrinkage_weft: 100.0,
                solidify_strength: 0.0,
            }],
            local_refinements: vec![],
            arrange: None,
        };
        let mesh = mesh_panel(&p).expect("concave panel with 2 holes should mesh");
        assert_eq!(mesh.hole_count, 2);
        assert_eq!(mesh.inverted_triangle_count(), 0);
        // Planar mesh with 2 holes: Euler characteristic V - E + F = 1 - 2 = -1
        assert_eq!(mesh.euler_characteristic(), -1);

        // Verify no triangle centroid falls inside either hole
        for &[a, b, c] in &mesh.triangles {
            let cen = [
                (mesh.uv[a as usize][0] + mesh.uv[b as usize][0] + mesh.uv[c as usize][0]) / 3.0,
                (mesh.uv[a as usize][1] + mesh.uv[b as usize][1] + mesh.uv[c as usize][1]) / 3.0,
            ];
            assert!(!point_in_polygon(cen, &p.holes[0]));
            assert!(!point_in_polygon(cen, &p.holes[1]));
        }
        // Verify Bond zone tagged some triangles
        let bonded = mesh.tri_zone_mods.iter().filter(|m| m.bend_scale > 2.5).count();
        assert!(bonded > 0, "expected bonded triangles in placket zone");

        // Verify negative test: moving hole outside outer loop returns HoleOutsideBoundary
        p.holes[0] = vec![[0.50, 0.10], [0.60, 0.10], [0.60, 0.20], [0.50, 0.20]];
        assert!(matches!(
            mesh_panel(&p),
            Err(MeshError::HoleOutsideBoundary { .. })
        ));
    }

    #[test]
    fn quad_aligned_and_local_refinement_density() {
        let mut p = rect_panel("pleat_skirt", 0.30, 0.40, 30.0, MeshMode::QuadAligned);
        p.local_refinements.push(LocalRefinement {
            edge_or_line: "top".into(),
            target_particle_distance_mm: 10.0,
            band_width_mm: 50.0,
        });
        let mesh = mesh_panel(&p).expect("quad aligned with local refinement");
        assert_eq!(mesh.inverted_triangle_count(), 0);
        assert_eq!(mesh.euler_characteristic(), 1);
        assert!(!mesh.quads.is_empty(), "expected interior grain-aligned quads");
        let top_verts = &mesh.named_edge_verts["top"];
        let bot_verts = &mesh.named_edge_verts["bottom"];
        assert!(
            top_verts.len() >= bot_verts.len() * 2,
            "refined top edge ({}) should have >= 2x vertices of unrefined bottom edge ({})",
            top_verts.len(),
            bot_verts.len()
        );
    }

    #[test]
    fn negative_cases_fail_fast_without_silent_skip() {
        // Self-intersecting bowtie
        let mut bowtie = rect_panel("bad", 0.2, 0.2, 20.0, MeshMode::Tri);
        bowtie.outer_loop = vec![[0.0, 0.0], [0.2, 0.2], [0.2, 0.0], [0.0, 0.2]];
        assert!(matches!(
            mesh_panel(&bowtie),
            Err(MeshError::SelfIntersecting { .. })
        ));

        // NaN coordinate
        let mut nan_p = rect_panel("nan", 0.2, 0.2, 20.0, MeshMode::Tri);
        nan_p.outer_loop[1][0] = f32::NAN;
        assert!(matches!(mesh_panel(&nan_p), Err(MeshError::NonFinite { .. })));

        // Degenerate 2-point loop
        let mut deg = rect_panel("deg", 0.2, 0.2, 20.0, MeshMode::Tri);
        deg.outer_loop = vec![[0.0, 0.0], [0.2, 0.0]];
        assert!(matches!(
            mesh_panel(&deg),
            Err(MeshError::DegenerateLoop { .. })
        ));
    }
}
