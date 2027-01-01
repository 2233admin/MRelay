use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};

pub const NONE: usize = usize::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    Outer,
    Hole,
    Internal,
    QuadPerimeter,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    v: [usize; 3],
    adj: [usize; 3],
    alive: bool,
    stamp: u32,
}

#[derive(Debug, Clone)]
pub struct RefinementBand {
    pub a: [f64; 2],
    pub b: [f64; 2],
    pub target_h: f64,
    pub band_w: f64,
}

#[derive(Debug, Clone)]
pub struct RuppertConfig {
    pub base_h_m: f64,
    pub min_angle_deg: f64,
    pub max_edge_ratio: f64,
    pub encroach_min_seg_ratio: f64,
    pub acute_min_seg_ratio: f64,
    pub acute_corner_deg: f64,
    pub max_steiner_points: usize,
    pub smoothing_passes: usize,
    pub is_quad_mode: bool,
}

impl Default for RuppertConfig {
    fn default() -> Self {
        Self {
            base_h_m: 0.015,
            min_angle_deg: 22.0,
            max_edge_ratio: 1.75,
            encroach_min_seg_ratio: 0.25,
            acute_min_seg_ratio: 0.20,
            acute_corner_deg: 35.0,
            max_steiner_points: 12_000,
            smoothing_passes: 5,
            is_quad_mode: false,
        }
    }
}

pub struct RuppertOutput {
    pub points: Vec<[f32; 2]>,
    pub triangles: Vec<[usize; 3]>,
    pub named_edge_chains: Vec<(String, Vec<usize>)>,
    pub internal_line_chains: Vec<(String, Vec<usize>)>,
    pub quads: Vec<[u32; 4]>,
}

#[derive(Debug, Clone, Copy)]
struct BadTriEntry {
    /// Higher score = worse triangle (processed first).
    priority: u64,
    tri_idx: usize,
    stamp: u32,
}

impl PartialEq for BadTriEntry {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.tri_idx == other.tri_idx && self.stamp == other.stamp
    }
}

impl Eq for BadTriEntry {}

impl PartialOrd for BadTriEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BadTriEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.tri_idx.cmp(&self.tri_idx))
    }
}

#[inline]
pub fn edge_key(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

#[inline]
pub fn orient2d_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
pub fn dist2_f64(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[inline]
pub fn dist_f64(a: [f64; 2], b: [f64; 2]) -> f64 {
    dist2_f64(a, b).sqrt()
}

pub fn point_to_segment_dist_f64(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-24 {
        return dist_f64(p, a);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let q = [a[0] + t * vx, a[1] + t * vy];
    dist_f64(p, q)
}

pub fn point_in_polygon_f64(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        let intersect =
            ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi + 1e-30) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Proper segment intersection (returns `Some((t, u, pt))` for strictly interior crossings).
pub fn segment_intersection_strict_f64(
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    d: [f64; 2],
) -> Option<(f64, f64, [f64; 2])> {
    let r = [b[0] - a[0], b[1] - a[1]];
    let s = [d[0] - c[0], d[1] - c[1]];
    let denom = r[0] * s[1] - r[1] * s[0];
    if denom.abs() < 1e-18 {
        return None;
    }
    let qp = [c[0] - a[0], c[1] - a[1]];
    let t = (qp[0] * s[1] - qp[1] * s[0]) / denom;
    let u = (qp[0] * r[1] - qp[1] * r[0]) / denom;
    let eps = 1e-7;
    if t > eps && t < 1.0 - eps && u > eps && u < 1.0 - eps {
        Some((t, u, [a[0] + t * r[0], a[1] + t * r[1]]))
    } else {
        None
    }
}

/// Exact-enough f64 in-circumcircle predicate for CCW triangle `(a, b, c)`.
#[inline]
fn in_circumcircle_ccw(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> bool {
    let ax = a[0] - p[0];
    let ay = a[1] - p[1];
    let bx = b[0] - p[0];
    let by = b[1] - p[1];
    let cx = c[0] - p[0];
    let cy = c[1] - p[1];

    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;

    let det = a2 * (bx * cy - by * cx) - b2 * (ax * cy - ay * cx) + c2 * (ax * by - ay * bx);
    let scale = (a2 + b2 + c2).max(1e-12);
    det > 1e-12 * scale * scale
}

fn circumcenter_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let bx = b[0] - a[0];
    let by = b[1] - a[1];
    let cx = c[0] - a[0];
    let cy = c[1] - a[1];
    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() < 1e-22 {
        return None;
    }
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (cy * b2 - by * c2) / d;
    let uy = (bx * c2 - cx * b2) / d;
    if !ux.is_finite() || !uy.is_finite() {
        return None;
    }
    Some([a[0] + ux, a[1] + uy])
}

/// Returns `(min_angle_deg, max_angle_deg, min_angle_vertex_local_idx, shortest_edge_len, max_edge_len)`.
pub fn triangle_angles_and_edges(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> (f64, f64, usize, f64, f64) {
    let l_bc = dist_f64(b, c);
    let l_ca = dist_f64(c, a);
    let l_ab = dist_f64(a, b);
    let min_e = l_bc.min(l_ca).min(l_ab);
    let max_e = l_bc.max(l_ca).max(l_ab);
    if min_e < 1e-12 {
        return (0.0, 180.0, 0, min_e, max_e);
    }
    let ang_a = ((l_ab * l_ab + l_ca * l_ca - l_bc * l_bc) / (2.0 * l_ab * l_ca))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let ang_b = ((l_ab * l_ab + l_bc * l_bc - l_ca * l_ca) / (2.0 * l_ab * l_bc))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let ang_c = ((l_bc * l_bc + l_ca * l_ca - l_ab * l_ab) / (2.0 * l_bc * l_ca))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();

    let (min_ang, min_idx) = if ang_a <= ang_b && ang_a <= ang_c {
        (ang_a, 0)
    } else if ang_b <= ang_c {
        (ang_b, 1)
    } else {
        (ang_c, 2)
    };
    let max_ang = ang_a.max(ang_b).max(ang_c);
    (min_ang, max_ang, min_idx, min_e, max_e)
}

#[inline]
pub fn local_h_at(p: [f64; 2], base_h_m: f64, bands: &[RefinementBand]) -> f64 {
    let mut h = base_h_m;
    for b in bands {
        let d = point_to_segment_dist_f64(p, b.a, b.b);
        if d < b.band_w {
            let t = (d / b.band_w).clamp(0.0, 1.0);
            let blended = b.target_h + (base_h_m - b.target_h) * t;
            h = h.min(blended);
        }
    }
    h.max(0.001)
}

/// Split intersecting or T-junction PSLG segments before initial CDT so all constraints
/// (outer loop, hole loops, internal lines) form a clean non-crossing PSLG.
pub fn resolve_pslg_intersections(
    points: &mut Vec<[f64; 2]>,
    constraints: &mut Vec<(usize, usize, ConstraintKind)>,
    named_edge_chains: &mut [(String, Vec<usize>)],
    internal_line_chains: &mut [(String, Vec<usize>)],
    outer_poly: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
) {
    let add_or_merge = |pts: &mut Vec<[f64; 2]>, p: [f64; 2]| -> usize {
        for (i, &q) in pts.iter().enumerate() {
            if dist2_f64(p, q) < 1e-14 {
                return i;
            }
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    let split_chains = |u: usize,
                        v: usize,
                        m: usize,
                        named: &mut [(String, Vec<usize>)],
                        internal: &mut [(String, Vec<usize>)]| {
        if m == u || m == v {
            return;
        }
        for (_, chain) in named.iter_mut().chain(internal.iter_mut()) {
            let mut i = 0;
            while i + 1 < chain.len() {
                if (chain[i] == u && chain[i + 1] == v) || (chain[i] == v && chain[i + 1] == u) {
                    chain.insert(i + 1, m);
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
    };

    // 1. Split segments at any existing vertex lying on their open interior (T-junctions / collinear)
    for _pass in 0..8 {
        let mut changed = false;
        let mut i = 0;
        while i < constraints.len() {
            let (u, v, kind) = constraints[i];
            if u == v {
                constraints.remove(i);
                continue;
            }
            let a = points[u];
            let b = points[v];
            let len = dist_f64(a, b);
            if len < 1e-10 {
                constraints.remove(i);
                continue;
            }
            let mut best_split: Option<(f64, usize)> = None;
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len2 = dx * dx + dy * dy;
            for (vi, &p) in points.iter().enumerate() {
                if vi == u || vi == v {
                    continue;
                }
                if point_to_segment_dist_f64(p, a, b) < 1e-6 {
                    let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2;
                    if t > 1e-6
                        && t < 1.0 - 1e-6
                        && best_split.is_none_or(|(bt, _)| t < bt)
                    {
                        best_split = Some((t, vi));
                    }
                }
            }
            if let Some((_, mid)) = best_split {
                constraints[i] = (u, mid, kind);
                constraints.push((mid, v, kind));
                split_chains(u, v, mid, named_edge_chains, internal_line_chains);
                changed = true;
            } else {
                i += 1;
            }
        }
        if !changed {
            break;
        }
    }

    // 2. Split any properly intersecting constraint segments (e.g. crossing internal lines or internal/boundary)
    for _pass in 0..16 {
        let mut found: Option<(usize, usize, [f64; 2])> = None;
        'outer_search: for i in 0..constraints.len() {
            let (u0, v0, _) = constraints[i];
            for (j, &(u1, v1, _)) in constraints.iter().enumerate().skip(i + 1) {
                if u0 == u1 || u0 == v1 || v0 == u1 || v0 == v1 {
                    continue;
                }
                if let Some((_, _, pt)) =
                    segment_intersection_strict_f64(points[u0], points[v0], points[u1], points[v1])
                {
                    found = Some((i, j, pt));
                    break 'outer_search;
                }
            }
        }
        if let Some((i, j, pt)) = found {
            let mid = add_or_merge(points, pt);
            let (u0, v0, k0) = constraints[i];
            let (u1, v1, k1) = constraints[j];
            constraints[i] = (u0, mid, k0);
            constraints[j] = (u1, mid, k1);
            constraints.push((mid, v0, k0));
            constraints.push((mid, v1, k1));
            split_chains(u0, v0, mid, named_edge_chains, internal_line_chains);
            split_chains(u1, v1, mid, named_edge_chains, internal_line_chains);
        } else {
            break;
        }
    }

    // 3. Remove any internal-line subsegment whose midpoint falls strictly outside the domain
    //    (e.g. an internal line that overshot the boundary) and deduplicate constraints.
    let in_domain = |p: [f64; 2]| -> bool {
        point_in_polygon_f64(p, outer_poly) && !holes.iter().any(|h| point_in_polygon_f64(p, h))
    };

    let mut seen: HashMap<(usize, usize), ConstraintKind> = HashMap::new();
    let mut cleaned = Vec::with_capacity(constraints.len());
    for &(u, v, kind) in constraints.iter() {
        if u == v || dist_f64(points[u], points[v]) < 1e-10 {
            continue;
        }
        let key = edge_key(u, v);
        if kind == ConstraintKind::Internal {
            let mid = [
                0.5 * (points[u][0] + points[v][0]),
                0.5 * (points[u][1] + points[v][1]),
            ];
            let on_existing = seen.contains_key(&key);
            if !on_existing && !in_domain(mid) {
                continue;
            }
        }
        if let Some(prev_kind) = seen.get(&key).copied() {
            // Outer/Hole priority over Internal
            if prev_kind == ConstraintKind::Internal && kind != ConstraintKind::Internal {
                seen.insert(key, kind);
                if let Some(entry) = cleaned
                    .iter_mut()
                    .find(|(a, b, _)| edge_key(*a, *b) == key)
                {
                    entry.2 = kind;
                }
            }
        } else {
            seen.insert(key, kind);
            cleaned.push((u, v, kind));
        }
    }
    *constraints = cleaned;
}

struct CdtMesh {
    points: Vec<[f64; 2]>,
    tris: Vec<Tri>,
    /// Active constrained edges keyed by `edge_key(u, v)`.
    constraints: BTreeMap<(usize, usize), ConstraintKind>,
    /// Vertices that must never be moved during smoothing (boundary, hole, internal line, quad corners).
    pinned_verts: HashSet<usize>,
    /// Vertices where two input constrained segments meet at an acute angle (< 60 deg).
    acute_verts: HashSet<usize>,
    /// Initial input corner angles (< 35 deg) recorded per acute corner vertex.
    very_acute_verts: HashMap<usize, f64>,
    /// Vertex chains for named boundary edges (kept updated on subsegment splits).
    named_edge_chains: Vec<(String, Vec<usize>)>,
    /// Vertex chains for internal lines (kept updated on subsegment splits).
    internal_line_chains: Vec<(String, Vec<usize>)>,
    /// Optional quad cells in `QuadAligned` mode.
    quads: Vec<[usize; 4]>,
    /// Super-triangle start index (only valid before exterior removal).
    super_start: usize,
    /// Last located triangle index to accelerate visibility walks.
    walk_hint: usize,
    /// Count of Steiner points inserted during Ruppert refinement.
    steiner_count: usize,
}

impl CdtMesh {
    fn new(
        input_points: Vec<[f64; 2]>,
        named_edge_chains: Vec<(String, Vec<usize>)>,
        internal_line_chains: Vec<(String, Vec<usize>)>,
    ) -> Self {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in &input_points {
            min_x = min_x.min(p[0]);
            min_y = min_y.min(p[1]);
            max_x = max_x.max(p[0]);
            max_y = max_y.max(p[1]);
        }
        let span = (max_x - min_x).max(max_y - min_y).max(1e-3);
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);

        let super_start = input_points.len();
        let mut points = Vec::with_capacity(input_points.len() + 256);
        points.extend_from_slice(&input_points);
        points.push([cx - 20.0 * span, cy - 10.0 * span]);
        points.push([cx + 20.0 * span, cy - 10.0 * span]);
        points.push([cx, cy + 25.0 * span]);

        let root_tri = Tri {
            v: [super_start, super_start + 1, super_start + 2],
            adj: [NONE, NONE, NONE],
            alive: true,
            stamp: 0,
        };

        Self {
            points,
            tris: vec![root_tri],
            constraints: BTreeMap::new(),
            pinned_verts: HashSet::new(),
            acute_verts: HashSet::new(),
            very_acute_verts: HashMap::new(),
            named_edge_chains,
            internal_line_chains,
            quads: Vec::new(),
            super_start,
            walk_hint: 0,
            steiner_count: 0,
        }
    }

    #[inline]
    fn is_constrained(&self, u: usize, v: usize) -> bool {
        self.constraints.contains_key(&edge_key(u, v))
    }

    #[inline]
    fn replace_adj(&mut self, neighbor: usize, old_tri: usize, new_tri: usize) {
        if neighbor == NONE {
            return;
        }
        let adj = &mut self.tris[neighbor].adj;
        for slot in adj.iter_mut() {
            if *slot == old_tri {
                *slot = new_tri;
                return;
            }
        }
    }

    /// Locate an alive triangle containing `p`.
    /// Returns `Some((tri_idx, on_edge_local_idx))` where `on_edge_local_idx` is `Some(k)`
    /// if `p` lies right on edge `(v[(k+1)%3], v[(k+2)%3])`.
    fn locate_point(&mut self, p: [f64; 2]) -> Option<(usize, Option<usize>)> {
        let mut cur = if self.walk_hint < self.tris.len() && self.tris[self.walk_hint].alive {
            self.walk_hint
        } else {
            self.tris.iter().position(|t| t.alive)?
        };

        // Visibility walk
        let max_steps = (self.tris.len() * 2).max(64);
        for _ in 0..max_steps {
            let tri = self.tris[cur];
            if !tri.alive {
                break;
            }
            let pa = self.points[tri.v[0]];
            let pb = self.points[tri.v[1]];
            let pc = self.points[tri.v[2]];

            let o0 = orient2d_f64(pb, pc, p); // opp v[0]
            let o1 = orient2d_f64(pc, pa, p); // opp v[1]
            let o2 = orient2d_f64(pa, pb, p); // opp v[2]

            let scale = (dist2_f64(pa, pb) + dist2_f64(pb, pc) + dist2_f64(pc, pa)).max(1e-18);
            let eps = 1e-11 * scale;

            if o0 >= -eps && o1 >= -eps && o2 >= -eps {
                self.walk_hint = cur;
                // Check if on an edge
                let on_edge = if o0.abs() <= eps {
                    Some(0)
                } else if o1.abs() <= eps {
                    Some(1)
                } else if o2.abs() <= eps {
                    Some(2)
                } else {
                    None
                };
                return Some((cur, on_edge));
            }

            // Pick the most negative edge that has a valid neighbor
            let mut next = NONE;
            let mut worst = 0.0_f64;
            for (k, o) in [(0, o0), (1, o1), (2, o2)] {
                if o < worst && tri.adj[k] != NONE && self.tris[tri.adj[k]].alive {
                    worst = o;
                    next = tri.adj[k];
                }
            }
            if next == NONE {
                break;
            }
            cur = next;
        }

        // Fallback exact linear scan over all alive triangles (handles concave domains cleanly)
        let mut best_fallback: Option<(f64, usize, Option<usize>)> = None;
        for (ti, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }
            let pa = self.points[tri.v[0]];
            let pb = self.points[tri.v[1]];
            let pc = self.points[tri.v[2]];
            let o0 = orient2d_f64(pb, pc, p);
            let o1 = orient2d_f64(pc, pa, p);
            let o2 = orient2d_f64(pa, pb, p);
            let scale = (dist2_f64(pa, pb) + dist2_f64(pb, pc) + dist2_f64(pc, pa)).max(1e-18);
            let eps = 1e-10 * scale;
            if o0 >= -eps && o1 >= -eps && o2 >= -eps {
                let min_o = o0.min(o1).min(o2);
                let on_edge = if o0.abs() <= eps {
                    Some(0)
                } else if o1.abs() <= eps {
                    Some(1)
                } else if o2.abs() <= eps {
                    Some(2)
                } else {
                    None
                };
                if best_fallback.is_none_or(|(bo, _, _)| min_o > bo) {
                    best_fallback = Some((min_o, ti, on_edge));
                }
            }
        }
        if let Some((_, ti, on_edge)) = best_fallback {
            self.walk_hint = ti;
            Some((ti, on_edge))
        } else {
            None
        }
    }

    /// Flip shared interior edge `(t0, k0)` unconditionally (caller checks convexity & non-constrained).
    /// Returns the 4 outer edges `(tri, local_edge)` that may need Delaunay re-checking.
    fn flip_edge(&mut self, t0: usize, k0: usize) -> Option<[(usize, usize); 4]> {
        let tri0 = self.tris[t0];
        if !tri0.alive {
            return None;
        }
        let t1 = tri0.adj[k0];
        if t1 == NONE || !self.tris[t1].alive {
            return None;
        }
        let tri1 = self.tris[t1];
        let k1 = (0..3).find(|&k| tri1.adj[k] == t0)?;

        let a = tri0.v[k0];
        let b = tri0.v[(k0 + 1) % 3];
        let c = tri0.v[(k0 + 2) % 3];
        let d = tri1.v[k1];

        // Strict convexity check
        let pa = self.points[a];
        let pb = self.points[b];
        let pc = self.points[c];
        let pd = self.points[d];
        let scale = (dist2_f64(pa, pb) + dist2_f64(pb, pc) + dist2_f64(pc, pd) + dist2_f64(pd, pa))
            .max(1e-18);
        if orient2d_f64(pa, pb, pd) <= 1e-12 * scale || orient2d_f64(pd, pc, pa) <= 1e-12 * scale {
            return None;
        }

        let n_ca = tri0.adj[(k0 + 1) % 3];
        let n_ab = tri0.adj[(k0 + 2) % 3];
        let n_bd = tri1.adj[(k1 + 1) % 3];
        let n_dc = tri1.adj[(k1 + 2) % 3];

        self.tris[t0].v = [a, b, d];
        self.tris[t0].adj = [n_bd, t1, n_ab];
        self.tris[t0].stamp = self.tris[t0].stamp.wrapping_add(1);

        self.tris[t1].v = [d, c, a];
        self.tris[t1].adj = [n_ca, t0, n_dc];
        self.tris[t1].stamp = self.tris[t1].stamp.wrapping_add(1);

        self.replace_adj(n_bd, t1, t0);
        self.replace_adj(n_ca, t0, t1);

        Some([(t0, 0), (t0, 2), (t1, 0), (t1, 2)])
    }

    /// Restore Constrained Delaunay property via Lawson flip stack.
    /// Records every touched triangle into `touched` if provided.
    fn lawson_restore(&mut self, mut stack: Vec<(usize, usize)>, mut touched: Option<&mut Vec<usize>>) {
        let mut flips = 0usize;
        let max_flips = (self.tris.len() * 6).max(256);
        while let Some((t0, k0)) = stack.pop() {
            if flips >= max_flips {
                break;
            }
            if t0 >= self.tris.len() || !self.tris[t0].alive {
                continue;
            }
            let tri0 = self.tris[t0];
            let t1 = tri0.adj[k0];
            if t1 == NONE || !self.tris[t1].alive {
                continue;
            }
            let u = tri0.v[(k0 + 1) % 3];
            let v = tri0.v[(k0 + 2) % 3];
            if self.is_constrained(u, v) {
                continue;
            }
            let tri1 = self.tris[t1];
            let Some(k1) = (0..3).find(|&k| tri1.adj[k] == t0) else {
                continue;
            };
            let a = tri0.v[k0];
            let d = tri1.v[k1];
            if a == d {
                continue;
            }
            let pa = self.points[a];
            let pu = self.points[u];
            let pv = self.points[v];
            let pd = self.points[d];

            // Delaunay test: flip if d is strictly inside circumcircle of (a, u, v)
            // OR (when near co-circular) flipping strictly improves min angle.
            let should_flip = if in_circumcircle_ccw(pa, pu, pv, pd) {
                true
            } else {
                let (o0, _, _, _, _) = triangle_angles_and_edges(pa, pu, pv);
                let (o1, _, _, _, _) = triangle_angles_and_edges(pd, pv, pu);
                let (n0, _, _, _, _) = triangle_angles_and_edges(pa, pu, pd);
                let (n1, _, _, _, _) = triangle_angles_and_edges(pd, pv, pa);
                n0.min(n1) > o0.min(o1) + 1e-4
            };

            if should_flip
                && let Some(outer_edges) = self.flip_edge(t0, k0)
            {
                flips += 1;
                if let Some(ref mut out) = touched {
                    out.push(t0);
                    out.push(t1);
                }
                stack.extend_from_slice(&outer_edges);
            }
        }
    }

    /// Insert existing vertex `vi` (already in `self.points`) into triangle `t` (1-to-3 split)
    /// or onto edge `(t, k)` (1-to-2 or 2-to-4 split), restoring Constrained Delaunay via Lawson flips.
    /// Returns all newly created or modified triangles.
    fn insert_vertex_at(&mut self, vi: usize, t: usize, on_edge: Option<usize>) -> Vec<usize> {
        let mut touched = Vec::with_capacity(8);
        let mut stack = Vec::with_capacity(8);

        if let Some(k0) = on_edge {
            self.split_tri_edge(t, k0, vi, &mut stack, &mut touched);
        } else {
            let tri = self.tris[t];
            let [a, b, c] = tri.v;
            let [n0, n1, n2] = tri.adj;

            let t0 = t;
            let t1 = self.tris.len();
            let t2 = t1 + 1;

            self.tris[t0] = Tri {
                v: [a, b, vi],
                adj: [t1, t2, n2],
                alive: true,
                stamp: tri.stamp.wrapping_add(1),
            };
            self.tris.push(Tri {
                v: [b, c, vi],
                adj: [t2, t0, n0],
                alive: true,
                stamp: 0,
            });
            self.tris.push(Tri {
                v: [c, a, vi],
                adj: [t0, t1, n1],
                alive: true,
                stamp: 0,
            });

            self.replace_adj(n0, t, t1);
            self.replace_adj(n1, t, t2);

            touched.extend_from_slice(&[t0, t1, t2]);
            stack.extend_from_slice(&[(t0, 2), (t1, 2), (t2, 2)]);
        }

        self.lawson_restore(stack, Some(&mut touched));
        touched
    }

    fn split_tri_edge(
        &mut self,
        t0: usize,
        k0: usize,
        vi: usize,
        stack: &mut Vec<(usize, usize)>,
        touched: &mut Vec<usize>,
    ) {
        let tri0 = self.tris[t0];
        let c = tri0.v[k0];
        let u = tri0.v[(k0 + 1) % 3];
        let v = tri0.v[(k0 + 2) % 3];
        let t1 = tri0.adj[k0];
        let n_vc = tri0.adj[(k0 + 1) % 3];
        let n_cu = tri0.adj[(k0 + 2) % 3];

        // If the edge being split was constrained, replace (u, v) with (u, vi) and (vi, v)
        if let Some(kind) = self.constraints.remove(&edge_key(u, v)) {
            self.constraints.insert(edge_key(u, vi), kind);
            self.constraints.insert(edge_key(vi, v), kind);
            self.pinned_verts.insert(vi);
            self.record_chain_split(u, v, vi);
        }

        if t1 == NONE || !self.tris[t1].alive {
            // 1-to-2 split on domain boundary
            let t0_b = self.tris.len();
            self.tris[t0] = Tri {
                v: [c, u, vi],
                adj: [NONE, t0_b, n_cu],
                alive: true,
                stamp: tri0.stamp.wrapping_add(1),
            };
            self.tris.push(Tri {
                v: [c, vi, v],
                adj: [NONE, n_vc, t0],
                alive: true,
                stamp: 0,
            });
            self.replace_adj(n_vc, t0, t0_b);
            touched.extend_from_slice(&[t0, t0_b]);
            stack.extend_from_slice(&[(t0, 2), (t0_b, 1)]);
        } else {
            // 2-to-4 split on interior / internal-line edge
            let tri1 = self.tris[t1];
            let Some(k1) = (0..3).find(|&k| tri1.adj[k] == t0) else {
                return;
            };
            let d = tri1.v[k1];
            let n_ud = tri1.adj[(k1 + 1) % 3];
            let n_dv = tri1.adj[(k1 + 2) % 3];

            let t0_b = self.tris.len();
            let t1_b = t0_b + 1;

            self.tris[t0] = Tri {
                v: [c, u, vi],
                adj: [t1_b, t0_b, n_cu],
                alive: true,
                stamp: tri0.stamp.wrapping_add(1),
            };
            self.tris.push(Tri {
                v: [c, vi, v],
                adj: [t1, n_vc, t0],
                alive: true,
                stamp: 0,
            });
            self.tris[t1] = Tri {
                v: [d, v, vi],
                adj: [t0_b, t1_b, n_dv],
                alive: true,
                stamp: tri1.stamp.wrapping_add(1),
            };
            self.tris.push(Tri {
                v: [d, vi, u],
                adj: [t0, n_ud, t1],
                alive: true,
                stamp: 0,
            });

            self.replace_adj(n_vc, t0, t0_b);
            self.replace_adj(n_ud, t1, t1_b);

            touched.extend_from_slice(&[t0, t0_b, t1, t1_b]);
            stack.extend_from_slice(&[(t0, 2), (t0_b, 1), (t1, 2), (t1_b, 1)]);
        }
    }

    fn record_chain_split(&mut self, u: usize, v: usize, m: usize) {
        for (_, chain) in self
            .named_edge_chains
            .iter_mut()
            .chain(self.internal_line_chains.iter_mut())
        {
            let mut i = 0;
            while i + 1 < chain.len() {
                if (chain[i] == u && chain[i + 1] == v) || (chain[i] == v && chain[i + 1] == u) {
                    chain.insert(i + 1, m);
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
    }

    /// Find `(tri_idx, local_edge_idx)` for an undirected edge `(u, v)`.
    fn find_edge(&self, u: usize, v: usize) -> Option<(usize, usize)> {
        let target = edge_key(u, v);
        for (ti, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }
            for k in 0..3 {
                let a = tri.v[(k + 1) % 3];
                let b = tri.v[(k + 2) % 3];
                if edge_key(a, b) == target {
                    return Some((ti, k));
                }
            }
        }
        None
    }

    /// Enforce constrained segment `(u, v)` into the triangulation via Sloan edge flipping.
    fn enforce_segment(&mut self, u: usize, v: usize, kind: ConstraintKind) {
        if u == v {
            return;
        }
        if self.find_edge(u, v).is_some() {
            self.constraints.entry(edge_key(u, v)).or_insert(kind);
            return;
        }

        // Check if any vertex lies almost collinearly on the open segment (u, v)
        let pu = self.points[u];
        let pv = self.points[v];
        let dx = pv[0] - pu[0];
        let dy = pv[1] - pu[1];
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-20 {
            return;
        }
        let mut mid_collinear: Option<(f64, usize)> = None;
        for (wi, &pw) in self.points.iter().enumerate() {
            if wi == u || wi == v || wi >= self.super_start {
                continue;
            }
            if point_to_segment_dist_f64(pw, pu, pv) < 1e-7 {
                let t = ((pw[0] - pu[0]) * dx + (pw[1] - pu[1]) * dy) / len2;
                if t > 1e-6
                    && t < 1.0 - 1e-6
                    && mid_collinear.is_none_or(|(bt, _)| t < bt)
                {
                    mid_collinear = Some((t, wi));
                }
            }
        }
        if let Some((_, w)) = mid_collinear {
            self.record_chain_split(u, v, w);
            self.enforce_segment(u, w, kind);
            self.enforce_segment(w, v, kind);
            return;
        }

        // Collect all edges strictly intersecting (u, v)
        let mut seen_cross: HashSet<(usize, usize)> = HashSet::new();
        let mut crossing: VecDeque<(usize, usize)> = VecDeque::new();
        for tri in &self.tris {
            if !tri.alive {
                continue;
            }
            for k in 0..3 {
                let a = tri.v[(k + 1) % 3];
                let b = tri.v[(k + 2) % 3];
                if a == u || a == v || b == u || b == v {
                    continue;
                }
                let key = edge_key(a, b);
                if !seen_cross.contains(&key)
                    && segment_intersection_strict_f64(pu, pv, self.points[a], self.points[b]).is_some()
                {
                    seen_cross.insert(key);
                    crossing.push_back(key);
                }
            }
        }

        let mut new_edges: Vec<(usize, usize)> = Vec::new();
        let max_iters = (crossing.len() * crossing.len() + 64).max(256);
        let mut iters = 0usize;

        while let Some((a, b)) = crossing.pop_front() {
            if iters >= max_iters {
                break;
            }
            iters += 1;

            let Some((t0, k0)) = self.find_edge(a, b) else {
                continue;
            };
            if self.is_constrained(a, b) {
                continue;
            }
            let t1 = self.tris[t0].adj[k0];
            if t1 == NONE || !self.tris[t1].alive {
                continue;
            }
            let Some(k1) = (0..3).find(|&k| self.tris[t1].adj[k] == t0) else {
                continue;
            };
            let c = self.tris[t0].v[k0];
            let d = self.tris[t1].v[k1];

            if self.flip_edge(t0, k0).is_some() {
                let new_key = edge_key(c, d);
                if c != u
                    && c != v
                    && d != u
                    && d != v
                    && segment_intersection_strict_f64(pu, pv, self.points[c], self.points[d]).is_some()
                {
                    crossing.push_back(new_key);
                } else {
                    new_edges.push(new_key);
                }
            } else {
                // Non-convex quad: defer until adjacent edges are flipped
                crossing.push_back((a, b));
            }
        }

        // Mark (u, v) constrained (only if edge now exists)
        if self.find_edge(u, v).is_some() {
            self.constraints.insert(edge_key(u, v), kind);
        }

        // Restore Delaunay on newly created edges (protecting all constrained edges)
        let mut stack = Vec::with_capacity(new_edges.len());
        for (a, b) in new_edges {
            if !self.is_constrained(a, b)
                && let Some((t, k)) = self.find_edge(a, b)
            {
                stack.push((t, k));
            }
        }
        self.lawson_restore(stack, None);
    }

    /// Remove all exterior, hole, and super-triangle faces, clearing boundary `adj` pointers to `NONE`.
    fn remove_exterior_triangles(&mut self, outer_poly: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) {
        let super_start = self.super_start;
        for tri in &mut self.tris {
            if !tri.alive {
                continue;
            }
            if tri.v[0] >= super_start || tri.v[1] >= super_start || tri.v[2] >= super_start {
                tri.alive = false;
                continue;
            }
            let a = self.points[tri.v[0]];
            let b = self.points[tri.v[1]];
            let c = self.points[tri.v[2]];
            if orient2d_f64(a, b, c) <= 1e-14 {
                tri.alive = false;
                continue;
            }
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
            let inside = point_in_polygon_f64(cen, outer_poly)
                && !holes.iter().any(|h| point_in_polygon_f64(cen, h));
            if !inside {
                tri.alive = false;
            }
        }
        let alive_flags: Vec<bool> = self.tris.iter().map(|t| t.alive).collect();
        for tri in &mut self.tris {
            if !tri.alive {
                continue;
            }
            for slot in &mut tri.adj {
                if *slot != NONE && !alive_flags[*slot] {
                    *slot = NONE;
                }
            }
        }
        // Reset walk_hint to a valid interior triangle
        self.walk_hint = self.tris.iter().position(|t| t.alive).unwrap_or(0);
    }

    /// Detect acute input corners where two constrained segments meet at < 60 deg (and < `acute_corner_deg`).
    fn detect_acute_corners(&mut self, acute_corner_deg: f64) {
        let mut adj_segs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (&(u, v), &kind) in &self.constraints {
            if kind == ConstraintKind::QuadPerimeter {
                continue;
            }
            adj_segs.entry(u).or_default().push(v);
            adj_segs.entry(v).or_default().push(u);
        }
        for (vi, nbs) in adj_segs {
            if nbs.len() < 2 {
                continue;
            }
            let pv = self.points[vi];
            let mut min_ang = 180.0_f64;
            for i in 0..nbs.len() {
                for j in (i + 1)..nbs.len() {
                    let a = self.points[nbs[i]];
                    let b = self.points[nbs[j]];
                    let va = [a[0] - pv[0], a[1] - pv[1]];
                    let vb = [b[0] - pv[0], b[1] - pv[1]];
                    let la = (va[0] * va[0] + va[1] * va[1]).sqrt();
                    let lb = (vb[0] * vb[0] + vb[1] * vb[1]).sqrt();
                    if la > 1e-12 && lb > 1e-12 {
                        let cos_a = ((va[0] * vb[0] + va[1] * vb[1]) / (la * lb)).clamp(-1.0, 1.0);
                        let deg = cos_a.acos().to_degrees();
                        min_ang = min_ang.min(deg);
                    }
                }
            }
            if min_ang < 60.0 {
                self.acute_verts.insert(vi);
            }
            if min_ang < acute_corner_deg {
                self.very_acute_verts.insert(vi, min_ang);
            }
        }
    }

    /// Compute split point along subsegment `(u, v)`.
    /// Uses concentric power-of-two circular shells around acute corners (Shewchuk's rule)
    /// to prevent ping-ponging near sharp input angles, and midpoint otherwise.
    fn compute_subsegment_split_point(&self, u: usize, v: usize, base_h_m: f64) -> [f64; 2] {
        let pu = self.points[u];
        let pv = self.points[v];
        let u_acute = self.acute_verts.contains(&u);
        let v_acute = self.acute_verts.contains(&v);
        if u_acute ^ v_acute {
            let (origin, other) = if u_acute { (pu, pv) } else { (pv, pu) };
            let len = dist_f64(origin, other);
            let r0 = (base_h_m * 0.25).max(1e-5);
            // Nearest power-of-two shell to 0.5 * len, clamped to [0.28, 0.72] * len
            let half = 0.5 * len;
            let k = (half / r0).log2().round();
            let shell_r = (r0 * 2.0_f64.powf(k)).clamp(0.28 * len, 0.72 * len);
            let t = shell_r / len;
            [
                origin[0] + t * (other[0] - origin[0]),
                origin[1] + t * (other[1] - origin[1]),
            ]
        } else {
            [0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1])]
        }
    }

    /// Split a constrained subsegment `(u, v)` (not `QuadPerimeter`), updating chains and restoring Delaunay.
    fn split_subsegment(&mut self, u: usize, v: usize, base_h_m: f64) -> Option<(usize, Vec<usize>)> {
        let kind = *self.constraints.get(&edge_key(u, v))?;
        if kind == ConstraintKind::QuadPerimeter {
            return None;
        }
        let (t0, k0) = self.find_edge(u, v)?;
        let split_pt = self.compute_subsegment_split_point(u, v, base_h_m);
        let new_vi = self.points.len();
        self.points.push(split_pt);
        self.steiner_count += 1;

        let mut stack = Vec::with_capacity(8);
        let mut touched = Vec::with_capacity(8);
        self.split_tri_edge(t0, k0, new_vi, &mut stack, &mut touched);
        self.lawson_restore(stack, Some(&mut touched));
        Some((new_vi, touched))
    }

    /// Check if `p` encroaches constrained subsegment `(u, v)` (lies strictly inside its diametral circle).
    #[inline]
    fn encroaches(&self, u: usize, v: usize, p: [f64; 2]) -> bool {
        let pu = self.points[u];
        let pv = self.points[v];
        let dot = (pu[0] - p[0]) * (pv[0] - p[0]) + (pu[1] - p[1]) * (pv[1] - p[1]);
        let len2 = dist2_f64(pu, pv);
        dot < -1e-11 * len2
    }

    /// Find all currently encroached splittable constrained subsegments (by any opposite triangle vertex).
    fn split_initial_encroached_subsegments(
        &mut self,
        cfg: &RuppertConfig,
        bands: &[RefinementBand],
    ) {
        for _round in 0..64 {
            if self.steiner_count >= cfg.max_steiner_points {
                break;
            }
            let mut to_split: Vec<(f64, usize, usize)> = Vec::new();
            let mut checked: HashSet<(usize, usize)> = HashSet::new();

            for tri in &self.tris {
                if !tri.alive {
                    continue;
                }
                for k in 0..3 {
                    let u = tri.v[(k + 1) % 3];
                    let v = tri.v[(k + 2) % 3];
                    let opp = tri.v[k];
                    let key = edge_key(u, v);
                    let Some(&kind) = self.constraints.get(&key) else {
                        continue;
                    };
                    if kind == ConstraintKind::QuadPerimeter || checked.contains(&key) {
                        continue;
                    }
                    if self.encroaches(u, v, self.points[opp]) {
                        let len = dist_f64(self.points[u], self.points[v]);
                        let mid = [
                            0.5 * (self.points[u][0] + self.points[v][0]),
                            0.5 * (self.points[u][1] + self.points[v][1]),
                        ];
                        let seg_h = local_h_at(mid, cfg.base_h_m, bands);
                        if len > cfg.encroach_min_seg_ratio * seg_h {
                            checked.insert(key);
                            to_split.push((len, key.0, key.1));
                        }
                    }
                }
            }
            if to_split.is_empty() {
                break;
            }
            // Split longest encroached subsegments first for well-graded refinement (deterministic tie-break)
            to_split.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
            let mut split_any = false;
            for (_, u, v) in to_split {
                if self.steiner_count >= cfg.max_steiner_points {
                    break;
                }
                if self.split_subsegment(u, v, cfg.base_h_m).is_some() {
                    split_any = true;
                }
            }
            if !split_any {
                break;
            }
        }
    }

    /// Check if triangle `ti` is strictly an interior quad-cell triangle (both legs are `QuadPerimeter`
    /// or all 3 vertices are part of the same quad cell).
    fn is_quad_interior_tri(&self, tri: &Tri, quad_verts_set: &HashSet<usize>) -> bool {
        if self.quads.is_empty() {
            return false;
        }
        if !quad_verts_set.contains(&tri.v[0])
            || !quad_verts_set.contains(&tri.v[1])
            || !quad_verts_set.contains(&tri.v[2])
        {
            return false;
        }
        let mut quad_edge_cnt = 0usize;
        for k in 0..3 {
            let u = tri.v[(k + 1) % 3];
            let v = tri.v[(k + 2) % 3];
            if self.constraints.get(&edge_key(u, v)) == Some(&ConstraintKind::QuadPerimeter) {
                quad_edge_cnt += 1;
            }
        }
        quad_edge_cnt >= 2
    }

    /// Check if a triangle's smallest angle is fixed by two incident constrained segments
    /// meeting at a very acute input corner (< `acute_corner_deg`).
    fn is_irreducible_acute_corner_tri(&self, tri: &Tri, min_idx: usize) -> bool {
        let apex = tri.v[min_idx];
        if !self.very_acute_verts.contains_key(&apex) {
            return false;
        }
        let b = tri.v[(min_idx + 1) % 3];
        let c = tri.v[(min_idx + 2) % 3];
        self.is_constrained(apex, b) && self.is_constrained(apex, c)
    }

    /// Compute Alper Ungor off-center (or circumcenter if closer / only oversized) for triangle `tri`.
    fn compute_offcenter_or_circumcenter(
        &self,
        tri: &Tri,
        target_angle_deg: f64,
        skinny: bool,
    ) -> Option<[f64; 2]> {
        let pa = self.points[tri.v[0]];
        let pb = self.points[tri.v[1]];
        let pc = self.points[tri.v[2]];
        let cc = circumcenter_f64(pa, pb, pc)?;
        if !skinny {
            return Some(cc);
        }

        // Identify shortest edge (p, q)
        let l0 = dist_f64(pb, pc);
        let l1 = dist_f64(pc, pa);
        let l2 = dist_f64(pa, pb);
        let (p, q, l) = if l0 <= l1 && l0 <= l2 {
            (pb, pc, l0)
        } else if l1 <= l2 {
            (pc, pa, l1)
        } else {
            (pa, pb, l2)
        };
        if l < 1e-12 {
            return Some(cc);
        }

        let m = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
        let vx = cc[0] - m[0];
        let vy = cc[1] - m[1];
        let d_cc = (vx * vx + vy * vy).sqrt();
        if d_cc < 1e-12 {
            return Some(cc);
        }

        let beta = 1.0 / (2.0 * target_angle_deg.to_radians().sin());
        let r2 = beta * l;
        let disc = (r2 * r2 - 0.25 * l * l).max(0.0);
        let h_off = r2 + disc.sqrt();

        if d_cc > h_off {
            let scale = h_off / d_cc;
            Some([m[0] + vx * scale, m[1] + vy * scale])
        } else {
            Some(cc)
        }
    }

    fn evaluate_bad_tri(
        &self,
        ti: usize,
        cfg: &RuppertConfig,
        bands: &[RefinementBand],
        quad_verts_set: &HashSet<usize>,
        active_target_angle: f64,
    ) -> Option<(BadTriEntry, bool)> {
        let tri = self.tris[ti];
        if !tri.alive {
            return None;
        }
        if cfg.is_quad_mode && self.is_quad_interior_tri(&tri, quad_verts_set) {
            return None;
        }
        let pa = self.points[tri.v[0]];
        let pb = self.points[tri.v[1]];
        let pc = self.points[tri.v[2]];
        let (min_ang, _max_ang, min_idx, min_e, max_e) = triangle_angles_and_edges(pa, pb, pc);
        let cen = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0];
        let lh = local_h_at(cen, cfg.base_h_m, bands);

        let irreducible_corner = self.is_irreducible_acute_corner_tri(&tri, min_idx);
        let skinny = min_ang < active_target_angle && !irreducible_corner;
        let oversized = max_e > cfg.max_edge_ratio * lh;

        if !skinny && !oversized {
            return None;
        }
        // Prevent micro-splitting around already-tiny edges unless severely skinny (< 15 deg)
        if min_e < 0.14 * lh && min_ang >= 15.0 {
            return None;
        }

        // Priority: skinny triangles first (smallest angle highest), then oversized triangles
        let priority = if skinny {
            let inv_ang = ((180.0 - min_ang).clamp(0.0, 180.0) * 1_000_000.0) as u64;
            (1u64 << 62) + inv_ang
        } else {
            ((max_e / lh.max(1e-6)).clamp(0.0, 1e6) * 1_000_000.0) as u64
        };
        Some((
            BadTriEntry {
                priority,
                tri_idx: ti,
                stamp: tri.stamp,
            },
            skinny,
        ))
    }

    /// Run full Ruppert refinement (encroached subsegment splitting + off-center Steiner insertion).
    fn refine_ruppert(&mut self, cfg: &RuppertConfig, bands: &[RefinementBand]) {
        self.split_initial_encroached_subsegments(cfg, bands);

        let quad_verts_set: HashSet<usize> = self
            .quads
            .iter()
            .flat_map(|q| q.iter().copied())
            .collect();

        let mut heap: BinaryHeap<BadTriEntry> = BinaryHeap::new();
        for ti in 0..self.tris.len() {
            if let Some((entry, _)) =
                self.evaluate_bad_tri(ti, cfg, bands, &quad_verts_set, cfg.min_angle_deg)
            {
                heap.push(entry);
            }
        }

        let mut skipped: HashSet<(usize, u32)> = HashSet::new();
        let mut iter_guard = 0usize;
        let max_iters = cfg.max_steiner_points * 8 + 2048;

        while let Some(entry) = heap.pop() {
            if self.steiner_count >= cfg.max_steiner_points || iter_guard >= max_iters {
                break;
            }
            iter_guard += 1;

            let ti = entry.tri_idx;
            if ti >= self.tris.len() || !self.tris[ti].alive || self.tris[ti].stamp != entry.stamp {
                continue;
            }
            if skipped.contains(&(ti, entry.stamp)) {
                continue;
            }

            // Relax slightly toward 20.5 deg if we've used > 65% of Steiner budget
            let active_target = if self.steiner_count * 100 > cfg.max_steiner_points * 65 {
                20.5_f64.min(cfg.min_angle_deg)
            } else {
                cfg.min_angle_deg
            };

            let Some((_, skinny)) =
                self.evaluate_bad_tri(ti, cfg, bands, &quad_verts_set, active_target)
            else {
                continue;
            };

            let tri = self.tris[ti];
            let pa = self.points[tri.v[0]];
            let pb = self.points[tri.v[1]];
            let pc = self.points[tri.v[2]];
            let (min_ang, _, _, _, _) = triangle_angles_and_edges(pa, pb, pc);
            let cen = [(pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0];

            let Some(p_cand) = self.compute_offcenter_or_circumcenter(&tri, active_target, skinny) else {
                skipped.insert((ti, tri.stamp));
                continue;
            };

            // 1. Check if p_cand encroaches any splittable constrained subsegment
            let seg_ratio = if min_ang < 15.0 {
                cfg.acute_min_seg_ratio
            } else {
                cfg.encroach_min_seg_ratio
            };

            let mut best_encroached: Option<(f64, usize, usize)> = None;
            let mut any_encroached_unsplit = false;

            for (&(u, v), &kind) in &self.constraints {
                if kind == ConstraintKind::QuadPerimeter {
                    continue;
                }
                if self.encroaches(u, v, p_cand) {
                    let len = dist_f64(self.points[u], self.points[v]);
                    let mid = [
                        0.5 * (self.points[u][0] + self.points[v][0]),
                        0.5 * (self.points[u][1] + self.points[v][1]),
                    ];
                    let seg_h = local_h_at(mid, cfg.base_h_m, bands);
                    if len > seg_ratio * seg_h {
                        if best_encroached.is_none_or(|(bl, _, _)| len > bl) {
                            best_encroached = Some((len, u, v));
                        }
                    } else {
                        any_encroached_unsplit = true;
                    }
                }
            }

            if let Some((_, u, v)) = best_encroached {
                if let Some((new_vi, touched)) = self.split_subsegment(u, v, cfg.base_h_m) {
                    // Cascade: if the new midpoint encroaches another splittable subsegment, split it too
                    let mut cascade_touched = touched;
                    self.split_encroached_by_vertex(new_vi, cfg, bands, &mut cascade_touched);
                    for &nt in &cascade_touched {
                        if let Some((e, _)) =
                            self.evaluate_bad_tri(nt, cfg, bands, &quad_verts_set, active_target)
                        {
                            heap.push(e);
                        }
                    }
                    // Also re-enqueue original triangle if still alive
                    if self.tris[ti].alive
                        && let Some((e, _)) =
                            self.evaluate_bad_tri(ti, cfg, bands, &quad_verts_set, active_target)
                    {
                        heap.push(e);
                    }
                } else {
                    skipped.insert((ti, tri.stamp));
                }
                continue;
            }

            if any_encroached_unsplit {
                // Encroached subsegment is already at minimum allowed length (acute corner guard).
                // Only skip if we cannot safely place centroid without encroaching.
                skipped.insert((ti, tri.stamp));
                continue;
            }

            // 2. Check if ray (cen -> p_cand) crosses any constrained subsegment (e.g. outside domain or across internal line)
            let mut crossed_seg: Option<(f64, usize, usize, ConstraintKind)> = None;
            for (&(u, v), &kind) in &self.constraints {
                if let Some((t_ray, _, _)) =
                    segment_intersection_strict_f64(cen, p_cand, self.points[u], self.points[v])
                    && crossed_seg.is_none_or(|(bt, _, _, _)| t_ray < bt)
                {
                    crossed_seg = Some((t_ray, u, v, kind));
                }
            }
            if let Some((_, u, v, kind)) = crossed_seg {
                if kind != ConstraintKind::QuadPerimeter {
                    let len = dist_f64(self.points[u], self.points[v]);
                    let mid = [
                        0.5 * (self.points[u][0] + self.points[v][0]),
                        0.5 * (self.points[u][1] + self.points[v][1]),
                    ];
                    let seg_h = local_h_at(mid, cfg.base_h_m, bands);
                    if len > cfg.acute_min_seg_ratio * seg_h
                        && let Some((new_vi, mut touched)) =
                            self.split_subsegment(u, v, cfg.base_h_m)
                    {
                        self.split_encroached_by_vertex(new_vi, cfg, bands, &mut touched);
                        for &nt in &touched {
                            if let Some((e, _)) = self.evaluate_bad_tri(
                                nt,
                                cfg,
                                bands,
                                &quad_verts_set,
                                active_target,
                            ) {
                                heap.push(e);
                            }
                        }
                        continue;
                    }
                }
                skipped.insert((ti, tri.stamp));
                continue;
            }

            // 3. Locate interior triangle containing p_cand
            let Some((loc_t, on_edge)) = self.locate_point(p_cand) else {
                skipped.insert((ti, tri.stamp));
                continue;
            };
            if cfg.is_quad_mode && self.is_quad_interior_tri(&self.tris[loc_t], &quad_verts_set) {
                skipped.insert((ti, tri.stamp));
                continue;
            }
            // Do not split a QuadPerimeter edge when p_cand lands on one
            if let Some(k) = on_edge {
                let u = self.tris[loc_t].v[(k + 1) % 3];
                let v = self.tris[loc_t].v[(k + 2) % 3];
                if self.constraints.get(&edge_key(u, v)) == Some(&ConstraintKind::QuadPerimeter) {
                    skipped.insert((ti, tri.stamp));
                    continue;
                }
            }

            // Guard against inserting too close to an existing vertex of loc_t
            let loc_tri = self.tris[loc_t];
            let lh_cand = local_h_at(p_cand, cfg.base_h_m, bands);
            let min_v_dist = loc_tri
                .v
                .iter()
                .map(|&vi| dist_f64(p_cand, self.points[vi]))
                .fold(f64::INFINITY, f64::min);
            if min_v_dist < 0.12 * lh_cand {
                skipped.insert((ti, tri.stamp));
                continue;
            }

            // Insert Steiner point p_cand
            let new_vi = self.points.len();
            self.points.push(p_cand);
            self.steiner_count += 1;

            let touched = self.insert_vertex_at(new_vi, loc_t, on_edge);
            for &nt in &touched {
                if let Some((e, _)) =
                    self.evaluate_bad_tri(nt, cfg, bands, &quad_verts_set, active_target)
                {
                    heap.push(e);
                }
            }
        }
    }

    fn split_encroached_by_vertex(
        &mut self,
        vi: usize,
        cfg: &RuppertConfig,
        bands: &[RefinementBand],
        touched_out: &mut Vec<usize>,
    ) {
        let p = self.points[vi];
        let mut queue: Vec<(usize, usize)> = Vec::new();
        for (&(u, v), &kind) in &self.constraints {
            if kind == ConstraintKind::QuadPerimeter || u == vi || v == vi {
                continue;
            }
            if self.encroaches(u, v, p) {
                let len = dist_f64(self.points[u], self.points[v]);
                let mid = [
                    0.5 * (self.points[u][0] + self.points[v][0]),
                    0.5 * (self.points[u][1] + self.points[v][1]),
                ];
                let seg_h = local_h_at(mid, cfg.base_h_m, bands);
                if len > cfg.encroach_min_seg_ratio * seg_h {
                    queue.push((u, v));
                }
            }
        }
        for (u, v) in queue {
            if self.steiner_count >= cfg.max_steiner_points {
                break;
            }
            if let Some((_, t)) = self.split_subsegment(u, v, cfg.base_h_m) {
                touched_out.extend(t);
            }
        }
    }

    /// Full pass of Constrained Delaunay Lawson flips across all unconstrained interior edges.
    fn full_lawson_pass(&mut self) {
        let mut stack = Vec::with_capacity(self.tris.len() * 3);
        for (ti, tri) in self.tris.iter().enumerate() {
            if !tri.alive {
                continue;
            }
            for k in 0..3 {
                if tri.adj[k] != NONE && tri.adj[k] > ti {
                    let u = tri.v[(k + 1) % 3];
                    let v = tri.v[(k + 2) % 3];
                    if !self.is_constrained(u, v) {
                        stack.push((ti, k));
                    }
                }
            }
        }
        self.lawson_restore(stack, None);
    }

    /// Quality-guided area-preserving smoothing on unconstrained interior vertices,
    /// followed by Constrained Delaunay Lawson flips after each pass.
    fn smooth_and_flip(&mut self, passes: usize) {
        for _ in 0..passes {
            let n_pts = self.points.len();
            let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
            let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_pts];

            for (ti, tri) in self.tris.iter().enumerate() {
                if !tri.alive {
                    continue;
                }
                let [a, b, c] = tri.v;
                vert_tris[a].push(ti);
                vert_tris[b].push(ti);
                vert_tris[c].push(ti);
                neighbors[a].push(b);
                neighbors[a].push(c);
                neighbors[b].push(a);
                neighbors[b].push(c);
                neighbors[c].push(a);
                neighbors[c].push(b);
            }

            for vi in 0..n_pts {
                if self.pinned_verts.contains(&vi) || vert_tris[vi].is_empty() {
                    continue;
                }
                neighbors[vi].sort_unstable();
                neighbors[vi].dedup();
                if neighbors[vi].is_empty() {
                    continue;
                }

                let old = self.points[vi];
                let old_min = self.ring_min_angle(&vert_tris[vi]);

                // Candidate 1: damped Laplacian centroid of 1-ring
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                for &nb in &neighbors[vi] {
                    sx += self.points[nb][0];
                    sy += self.points[nb][1];
                }
                let cnt = neighbors[vi].len() as f64;
                let mean = [sx / cnt, sy / cnt];
                let cand1 = [0.35 * old[0] + 0.65 * mean[0], 0.35 * old[1] + 0.65 * mean[1]];

                // Candidate 2: area-weighted circumcenter / centroid blend (ODT-like)
                let mut wx = 0.0_f64;
                let mut wy = 0.0_f64;
                let mut wsum = 0.0_f64;
                for &ti in &vert_tris[vi] {
                    let [a, b, c] = self.tris[ti].v;
                    let area = 0.5 * orient2d_f64(self.points[a], self.points[b], self.points[c]);
                    if area > 1e-14 {
                        let cx = (self.points[a][0] + self.points[b][0] + self.points[c][0]) / 3.0;
                        let cy = (self.points[a][1] + self.points[b][1] + self.points[c][1]) / 3.0;
                        wx += area * cx;
                        wy += area * cy;
                        wsum += area;
                    }
                }
                let cand2 = if wsum > 1e-14 {
                    [0.3 * old[0] + 0.7 * (wx / wsum), 0.3 * old[1] + 0.7 * (wy / wsum)]
                } else {
                    cand1
                };

                // Candidate 3: half-step toward Laplacian mean
                let cand3 = [0.65 * old[0] + 0.35 * mean[0], 0.65 * old[1] + 0.35 * mean[1]];

                let mut best_pt = old;
                let mut best_min = old_min;

                for cand in [cand1, cand2, cand3] {
                    self.points[vi] = cand;
                    if self.ring_all_ccw(&vert_tris[vi]) {
                        let new_min = self.ring_min_angle(&vert_tris[vi]);
                        if new_min > best_min + 1e-3 {
                            best_min = new_min;
                            best_pt = cand;
                        }
                    }
                }
                self.points[vi] = best_pt;
            }

            self.full_lawson_pass();
        }
    }

    fn ring_all_ccw(&self, ring: &[usize]) -> bool {
        ring.iter().all(|&ti| {
            let [a, b, c] = self.tris[ti].v;
            let pa = self.points[a];
            let pb = self.points[b];
            let pc = self.points[c];
            let scale = (dist2_f64(pa, pb) + dist2_f64(pb, pc) + dist2_f64(pc, pa)).max(1e-18);
            orient2d_f64(pa, pb, pc) > 1e-11 * scale
        })
    }

    fn ring_min_angle(&self, ring: &[usize]) -> f64 {
        ring.iter()
            .map(|&ti| {
                let [a, b, c] = self.tris[ti].v;
                triangle_angles_and_edges(self.points[a], self.points[b], self.points[c]).0
            })
            .fold(180.0_f64, f64::min)
    }

    /// In `QuadAligned` mode, if any transition triangle touching a perimeter quad still has
    /// `min_angle < min_ok_deg`, release that boundary-most quad into triangles and polish.
    fn release_sliver_perimeter_quads(
        &mut self,
        min_ok_deg: f64,
        cfg: &RuppertConfig,
        bands: &[RefinementBand],
    ) {
        if self.quads.is_empty() {
            return;
        }
        let mut released_any = false;
        let mut bad_quad_indices: HashSet<usize> = HashSet::new();

        for tri in &self.tris {
            if !tri.alive {
                continue;
            }
            let (min_ang, _, _, _, _) = triangle_angles_and_edges(
                self.points[tri.v[0]],
                self.points[tri.v[1]],
                self.points[tri.v[2]],
            );
            if min_ang < min_ok_deg {
                for (qi, q) in self.quads.iter().enumerate() {
                    if tri.v.iter().any(|v| q.contains(v)) {
                        bad_quad_indices.insert(qi);
                    }
                }
            }
        }

        if bad_quad_indices.is_empty() {
            return;
        }

        // Remove flagged quads and rebuild QuadPerimeter constraints from remaining quads
        let mut kept_quads = Vec::with_capacity(self.quads.len());
        let mut released_verts: HashSet<usize> = HashSet::new();
        for (qi, &q) in self.quads.iter().enumerate() {
            if bad_quad_indices.contains(&qi) {
                released_any = true;
                for v in q {
                    released_verts.insert(v);
                }
            } else {
                kept_quads.push(q);
            }
        }
        if !released_any {
            return;
        }

        self.quads = kept_quads;
        self.constraints
            .retain(|_, k| *k != ConstraintKind::QuadPerimeter);

        let mut remaining_quad_verts: HashSet<usize> = HashSet::new();
        for &q in &self.quads {
            for i in 0..4 {
                let u = q[i];
                let v = q[(i + 1) % 4];
                remaining_quad_verts.insert(u);
                self.constraints
                    .entry(edge_key(u, v))
                    .or_insert(ConstraintKind::QuadPerimeter);
            }
        }
        // Unpin released vertices that are not on any remaining quad or PSLG constraint
        let mut pslg_verts: HashSet<usize> = HashSet::new();
        for (&(u, v), &k) in &self.constraints {
            if k != ConstraintKind::QuadPerimeter {
                pslg_verts.insert(u);
                pslg_verts.insert(v);
            }
        }
        for v in released_verts {
            if !remaining_quad_verts.contains(&v) && !pslg_verts.contains(&v) {
                self.pinned_verts.remove(&v);
            }
        }

        self.full_lawson_pass();
        self.refine_ruppert(cfg, bands);
        self.smooth_and_flip(3);
    }

    /// Compact used vertices and convert to final f32 output, preserving all chains and quads.
    fn into_output(self) -> RuppertOutput {
        let mut used_map: Vec<usize> = vec![NONE; self.points.len()];
        let mut out_points: Vec<[f32; 2]> = Vec::new();
        let mut out_tris: Vec<[usize; 3]> = Vec::new();

        for tri in &self.tris {
            if !tri.alive {
                continue;
            }
            let mut tv = [0usize; 3];
            for (slot, &vi) in tv.iter_mut().zip(tri.v.iter()) {
                if used_map[vi] == NONE {
                    used_map[vi] = out_points.len();
                    out_points.push([self.points[vi][0] as f32, self.points[vi][1] as f32]);
                }
                *slot = used_map[vi];
            }
            // Enforce positive f32 orientation
            let pa = out_points[tv[0]];
            let pb = out_points[tv[1]];
            let pc = out_points[tv[2]];
            let o = (pb[0] as f64 - pa[0] as f64) * (pc[1] as f64 - pa[1] as f64)
                - (pb[1] as f64 - pa[1] as f64) * (pc[0] as f64 - pa[0] as f64);
            if o < 0.0 {
                tv.swap(1, 2);
            }
            out_tris.push(tv);
        }

        let remap_chains = |chains: Vec<(String, Vec<usize>)>| -> Vec<(String, Vec<usize>)> {
            chains
                .into_iter()
                .map(|(name, chain)| {
                    let mut mapped: Vec<usize> = Vec::with_capacity(chain.len());
                    for vi in chain {
                        let nv = used_map[vi];
                        if nv != NONE && mapped.last().copied() != Some(nv) {
                            mapped.push(nv);
                        }
                    }
                    (name, mapped)
                })
                .collect()
        };

        let named_edge_chains = remap_chains(self.named_edge_chains);
        let internal_line_chains = remap_chains(self.internal_line_chains);

        let mut out_quads = Vec::with_capacity(self.quads.len());
        for q in self.quads {
            let m0 = used_map[q[0]];
            let m1 = used_map[q[1]];
            let m2 = used_map[q[2]];
            let m3 = used_map[q[3]];
            if m0 != NONE && m1 != NONE && m2 != NONE && m3 != NONE {
                out_quads.push([m0 as u32, m1 as u32, m2 as u32, m3 as u32]);
            }
        }

        RuppertOutput {
            points: out_points,
            triangles: out_tris,
            named_edge_chains,
            internal_line_chains,
            quads: out_quads,
        }
    }
}

/// Build an initial Constrained Delaunay Triangulation and run Ruppert / Ungor refinement,
/// acute-corner protection, and quality-guided smoothing.
#[allow(clippy::too_many_arguments)]
pub fn run_ruppert_cdt(
    mut points: Vec<[f64; 2]>,
    mut constraints: Vec<(usize, usize, ConstraintKind)>,
    mut named_edge_chains: Vec<(String, Vec<usize>)>,
    mut internal_line_chains: Vec<(String, Vec<usize>)>,
    quads: Vec<[usize; 4]>,
    outer_poly: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    bands: &[RefinementBand],
    cfg: &RuppertConfig,
) -> Result<RuppertOutput, String> {
    if points.len() < 3 {
        return Err("fewer than 3 input points for CDT".into());
    }

    // 1. Pre-split any intersecting or T-junction PSLG segments (non-quad constraints)
    resolve_pslg_intersections(
        &mut points,
        &mut constraints,
        &mut named_edge_chains,
        &mut internal_line_chains,
        outer_poly,
        holes,
    );

    // Add QuadPerimeter edges (quads have already been cleared of PSLG intersections)
    for &q in &quads {
        for i in 0..4 {
            let u = q[i];
            let v = q[(i + 1) % 4];
            constraints.push((u, v, ConstraintKind::QuadPerimeter));
        }
    }

    let n_input = points.len();
    let mut mesh = CdtMesh::new(points, named_edge_chains, internal_line_chains);
    mesh.quads = quads;

    // Mark all constrained vertices as pinned during smoothing
    for &(u, v, _) in &constraints {
        mesh.pinned_verts.insert(u);
        mesh.pinned_verts.insert(v);
    }

    // 2. Incremental Bowyer-Watson / Lawson Delaunay insertion of all initial vertices
    for vi in 0..n_input {
        let p = mesh.points[vi];
        if let Some((t, on_edge)) = mesh.locate_point(p) {
            // Skip duplicate vertex if nearly identical to a corner of t
            let dup = mesh.tris[t]
                .v
                .iter()
                .any(|&tv| dist2_f64(mesh.points[tv], p) < 1e-18);
            if !dup {
                mesh.insert_vertex_at(vi, t, on_edge);
            }
        }
    }

    // 3. Enforce all PSLG constrained edges first, then QuadPerimeter edges
    for &(u, v, kind) in &constraints {
        if kind != ConstraintKind::QuadPerimeter {
            mesh.enforce_segment(u, v, kind);
        }
    }
    for &(u, v, kind) in &constraints {
        if kind == ConstraintKind::QuadPerimeter {
            mesh.enforce_segment(u, v, kind);
        }
    }

    // 4. Remove exterior, hole, and super-triangle faces
    mesh.remove_exterior_triangles(outer_poly, holes);
    if !mesh.tris.iter().any(|t| t.alive) {
        return Err("no interior triangles produced after domain clipping".into());
    }

    // 5. Initial Constrained Delaunay flip pass + acute corner detection
    mesh.full_lawson_pass();
    mesh.detect_acute_corners(cfg.acute_corner_deg);

    // 6. Ruppert refinement (encroached subsegments + off-center Steiner insertion)
    mesh.refine_ruppert(cfg, bands);

    // 7. Area-preserving quality-guided interior smoothing + Lawson flips
    mesh.smooth_and_flip(cfg.smoothing_passes);

    // 8. In QuadAligned mode, release any perimeter quad causing a severe transition sliver
    if cfg.is_quad_mode {
        mesh.release_sliver_perimeter_quads(16.0, cfg, bands);
    }

    // 9. Final verification polish if any non-corner sliver below 20 deg slipped through smoothing
    if !cfg.is_quad_mode {
        let has_sliver = mesh.tris.iter().any(|tri| {
            if !tri.alive {
                return false;
            }
            let (min_ang, _, min_idx, _, _) = triangle_angles_and_edges(
                mesh.points[tri.v[0]],
                mesh.points[tri.v[1]],
                mesh.points[tri.v[2]],
            );
            min_ang < 20.0 && !mesh.is_irreducible_acute_corner_tri(tri, min_idx)
        });
        if has_sliver && mesh.steiner_count < cfg.max_steiner_points {
            let mut polish_cfg = cfg.clone();
            polish_cfg.min_angle_deg = 21.5;
            mesh.refine_ruppert(&polish_cfg, bands);
            mesh.smooth_and_flip(2);
        }
    }

    Ok(mesh.into_output())
}
