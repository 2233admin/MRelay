mod brep_sample;
mod ruppert;

use crate::brep_sample::{sample_brep_boundary, should_use_brep_sampling};
use crate::ruppert::{
    ConstraintKind, RefinementBand, RuppertConfig, dist_f64, dist2_f64, local_h_at,
    point_in_polygon_f64, point_to_segment_dist_f64, run_ruppert_cdt,
    segment_intersection_strict_f64, triangle_angles_and_edges,
};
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

/// Comprehensive geometric and topological quality summary for a meshed garment panel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeshQualityReport {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub min_angle_deg: f32,
    pub max_angle_deg: f32,
    pub sliver_count_lt_10deg: usize,
    pub sliver_count_lt_20deg: usize,
    pub max_aspect_ratio: f32,
    pub euler_characteristic: i32,
    pub internal_lines_conformal: bool,
}

fn default_strengthen_scale_mesh() -> f32 {
    4.0
}
fn default_true_mesh() -> bool {
    true
}
fn default_one_mesh() -> f32 {
    1.0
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
    /// Ordered vertex chains for each internal line (`u32` indices).
    pub internal_line_verts: HashMap<String, Vec<u32>>,
    /// Ordered vertex chains for each internal line (`usize` indices, conformal mesh edge chains).
    #[serde(default)]
    pub internal_line_vertices: HashMap<String, Vec<usize>>,
    /// Number of interior holes meshed.
    pub hole_count: usize,
    /// MD Freeze: fixed in place (`inv_mass = 0`) while remaining an active collision obstacle.
    #[serde(default)]
    pub frozen: bool,
    /// MD Strengthen: temporarily stiffens stretch & bending without mutating fabric preset.
    #[serde(default)]
    pub strengthened: bool,
    /// MD Strengthen multiplier (default 4.0).
    #[serde(default = "default_strengthen_scale_mesh")]
    pub strengthen_scale: f32,
    /// MD Deactivate: skipped during integration, gravity, and collision.
    #[serde(default)]
    pub deactivated: bool,
    /// When `deactivated == true`, also skip seams touching this panel.
    #[serde(default = "default_true_mesh")]
    pub deactivate_sewing: bool,
    /// MD Solidify position/shape retention strength in `[0, 1]`.
    #[serde(default)]
    pub solidify_strength: f32,
    /// MD Solidify dihedral angle retention strength in `[0, 1]`.
    #[serde(default)]
    pub solidify_angle_strength: f32,
    /// MD Warp shrinkage multiplier (`<1.0` shrinks, `>1.0` stretches; default 1.0).
    #[serde(default = "default_one_mesh")]
    pub shrinkage_warp: f32,
    /// MD Weft shrinkage multiplier (`<1.0` shrinks, `>1.0` stretches; default 1.0).
    #[serde(default = "default_one_mesh")]
    pub shrinkage_weft: f32,
    /// Physical/collision/render thickness in mm (default 1.0).
    #[serde(default = "default_one_mesh")]
    pub thickness_mm: f32,
    /// Internal line fold metadata: `internal_line_id -> (fold_angle_deg, fold_strength)`.
    #[serde(default)]
    pub internal_line_folds: HashMap<String, (f32, f32)>,
}

/// Compute minimum interior angle in degrees of triangle `(a, b, c)`.
pub fn triangle_min_angle_deg(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    let ab = ((b[0] - a[0]) as f64).hypot((b[1] - a[1]) as f64);
    let bc = ((c[0] - b[0]) as f64).hypot((c[1] - b[1]) as f64);
    let ca = ((a[0] - c[0]) as f64).hypot((a[1] - c[1]) as f64);
    if ab < 1e-12 || bc < 1e-12 || ca < 1e-12 {
        return 0.0;
    }
    let ang_a = ((ab * ab + ca * ca - bc * bc) / (2.0 * ab * ca))
        .clamp(-1.0, 1.0)
        .acos();
    let ang_b = ((ab * ab + bc * bc - ca * ca) / (2.0 * ab * bc))
        .clamp(-1.0, 1.0)
        .acos();
    let ang_c = ((bc * bc + ca * ca - ab * ab) / (2.0 * bc * ca))
        .clamp(-1.0, 1.0)
        .acos();
    ang_a.min(ang_b).min(ang_c).to_degrees() as f32
}

/// Inspect topological and angular quality metrics of a `PanelMesh`.
pub fn inspect_mesh_quality(mesh: &PanelMesh) -> MeshQualityReport {
    let mut min_angle = if mesh.triangles.is_empty() {
        0.0_f64
    } else {
        180.0_f64
    };
    let mut max_angle = 0.0_f64;
    let mut sliver_10 = 0usize;
    let mut sliver_20 = 0usize;
    let mut max_aspect = 1.0_f64;

    let mut edge_set: HashSet<(u32, u32)> = HashSet::with_capacity(mesh.triangles.len() * 2);

    for &[a, b, c] in &mesh.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edge_set.insert(if u < v { (u, v) } else { (v, u) });
        }
        let pa = [mesh.uv[a as usize][0] as f64, mesh.uv[a as usize][1] as f64];
        let pb = [mesh.uv[b as usize][0] as f64, mesh.uv[b as usize][1] as f64];
        let pc = [mesh.uv[c as usize][0] as f64, mesh.uv[c as usize][1] as f64];
        let (tri_min, tri_max, _, _, _) = triangle_angles_and_edges(pa, pb, pc);

        min_angle = min_angle.min(tri_min);
        max_angle = max_angle.max(tri_max);
        if tri_min < 10.0 {
            sliver_10 += 1;
        }
        if tri_min < 20.0 {
            sliver_20 += 1;
        }

        // Normalized aspect ratio R / (2r) = (a * b * c * s) / (8 * Area^2) (>= 1.0; 1.0 for equilateral)
        let la = dist_f64(pb, pc);
        let lb = dist_f64(pc, pa);
        let lc = dist_f64(pa, pb);
        let s = 0.5 * (la + lb + lc);
        let area = 0.5 * ruppert::orient2d_f64(pa, pb, pc).abs();
        let aspect = if area > 1e-18 {
            (la * lb * lc * s) / (8.0 * area * area)
        } else {
            f64::INFINITY
        };
        if aspect > max_aspect {
            max_aspect = aspect;
        }
    }

    let mut internal_lines_conformal = true;
    for chain in mesh.internal_line_verts.values() {
        if chain.len() < 2 {
            internal_lines_conformal = false;
            break;
        }
        for w in chain.windows(2) {
            let key = if w[0] < w[1] { (w[0], w[1]) } else { (w[1], w[0]) };
            if !edge_set.contains(&key) {
                internal_lines_conformal = false;
                break;
            }
        }
        if !internal_lines_conformal {
            break;
        }
    }
    if internal_lines_conformal {
        for chain in mesh.internal_line_vertices.values() {
            if chain.len() < 2 {
                internal_lines_conformal = false;
                break;
            }
            for w in chain.windows(2) {
                let u = w[0] as u32;
                let v = w[1] as u32;
                let key = if u < v { (u, v) } else { (v, u) };
                if !edge_set.contains(&key) {
                    internal_lines_conformal = false;
                    break;
                }
            }
            if !internal_lines_conformal {
                break;
            }
        }
    }

    MeshQualityReport {
        vertex_count: mesh.uv.len(),
        triangle_count: mesh.triangles.len(),
        min_angle_deg: min_angle as f32,
        max_angle_deg: max_angle as f32,
        sliver_count_lt_10deg: sliver_10,
        sliver_count_lt_20deg: sliver_20,
        max_aspect_ratio: max_aspect as f32,
        euler_characteristic: mesh.euler_characteristic() as i32,
        internal_lines_conformal,
    }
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
            .map(|&[a, b, c]| {
                triangle_min_angle_deg(
                    self.uv[a as usize],
                    self.uv[b as usize],
                    self.uv[c as usize],
                )
            })
            .fold(180.0_f32, f32::min)
    }

    /// Count sliver triangles whose minimum interior angle falls below `threshold_deg`.
    pub fn sliver_count(&self, threshold_deg: f32) -> usize {
        self.triangles
            .iter()
            .filter(|&&[a, b, c]| {
                triangle_min_angle_deg(
                    self.uv[a as usize],
                    self.uv[b as usize],
                    self.uv[c as usize],
                ) < threshold_deg
            })
            .count()
    }

    /// Return the conformal ordered mesh vertex chain for internal line `id`, if present.
    pub fn internal_line_vertex_chain(&self, id: &str) -> Option<&[usize]> {
        self.internal_line_vertices.get(id).map(Vec::as_slice)
    }

    /// Inspect comprehensive mesh quality metrics for this panel.
    pub fn inspect_quality(&self) -> MeshQualityReport {
        inspect_mesh_quality(self)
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

fn signed_area_f64(loop_pts: &[[f64; 2]]) -> f64 {
    let n = loop_pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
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
pub fn sample_cubic_bezier(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    samples: usize,
) -> Vec<[f32; 2]> {
    let steps = samples.max(2);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let u = 1.0 - t;
        let x = u * u * u * p0[0]
            + 3.0 * u * u * t * p1[0]
            + 3.0 * u * t * t * p2[0]
            + t * t * t * p3[0];
        let y = u * u * u * p0[1]
            + 3.0 * u * u * t * p1[1]
            + 3.0 * u * t * t * p2[1]
            + t * t * t * p3[1];
        out.push([x, y]);
    }
    out
}

fn validate_outer_and_holes(
    panel_id: &str,
    outer_f32: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
) -> Result<(), MeshError> {
    check_loop_valid(panel_id, outer_f32)?;

    for (h_idx, hole) in holes.iter().enumerate() {
        check_loop_valid(panel_id, hole)?;
        for &p in hole {
            if !point_in_polygon(p, outer_f32) {
                return Err(MeshError::HoleOutsideBoundary {
                    panel: panel_id.to_string(),
                    hole_idx: h_idx,
                });
            }
        }
        let no = outer_f32.len();
        let nh = hole.len();
        for i in 0..no {
            for j in 0..nh {
                if segments_intersect(
                    outer_f32[i],
                    outer_f32[(i + 1) % no],
                    hole[j],
                    hole[(j + 1) % nh],
                    false,
                ) {
                    return Err(MeshError::HoleOutsideBoundary {
                        panel: panel_id.to_string(),
                        hole_idx: h_idx,
                    });
                }
            }
        }
    }
    for h0 in 0..holes.len() {
        for h1 in (h0 + 1)..holes.len() {
            let a = &holes[h0];
            let b = &holes[h1];
            if point_in_polygon(a[0], b) || point_in_polygon(b[0], a) {
                return Err(MeshError::OverlappingHoles {
                    panel: panel_id.to_string(),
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
                            panel: panel_id.to_string(),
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

/// Validate panel 2D loops (outer loop or parametric curve B-Rep, holes, zones) before meshing.
pub fn validate_panel_2d(spec: &PanelSpecV2) -> Result<(), MeshError> {
    if !spec.particle_distance_mm.is_finite()
        || spec.particle_distance_mm < 1.0
        || spec.particle_distance_mm > 500.0
    {
        return Err(MeshError::InvalidParticleDistance(
            spec.particle_distance_mm,
            spec.id.clone(),
        ));
    }
    let base_h_m = (spec.particle_distance_mm as f64) * 1e-3;
    if should_use_brep_sampling(spec, base_h_m) {
        let sampled = sample_brep_boundary(spec, base_h_m, &[], &[])?;
        let outer_f32: Vec<[f32; 2]> = sampled
            .outer_loop
            .iter()
            .map(|&[x, y]| [x as f32, y as f32])
            .collect();
        validate_outer_and_holes(&spec.id, &outer_f32, &spec.holes)
    } else {
        validate_outer_and_holes(&spec.id, &spec.outer_loop, &spec.holes)
    }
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
            m.solidify_strength = m
                .solidify_strength
                .max(z.solidify_strength.clamp(0.0, 1.0));
        }
    }
    m
}

/// Headless 2D pattern mesher supporting direct Parametric Curve B-Rep adaptive sampling,
/// Ruppert-refined Constrained Delaunay Triangulation (`min_angle >= 20 deg`), holes,
/// conformal internal lines, notches, local seam/shirring refinement, grain-aligned quad/tri modes,
/// and local Bond/Skive/Steam/Solidify zones.
pub fn mesh_panel(spec: &PanelSpecV2) -> Result<PanelMesh, MeshError> {
    if !spec.particle_distance_mm.is_finite()
        || spec.particle_distance_mm < 1.0
        || spec.particle_distance_mm > 500.0
    {
        return Err(MeshError::InvalidParticleDistance(
            spec.particle_distance_mm,
            spec.id.clone(),
        ));
    }

    let base_h_m = (spec.particle_distance_mm as f64) * 1e-3;
    let internal_pts_f64: Vec<[f64; 2]> = spec
        .internal_lines
        .iter()
        .flat_map(|il| il.points_2d.iter().map(|&[x, y]| [x as f64, y as f64]))
        .collect();

    // Check internal-line coordinates are finite
    for &p in &internal_pts_f64 {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(MeshError::NonFinite {
                panel: spec.id.clone(),
            });
        }
    }

    let mut points: Vec<[f64; 2]> = Vec::new();
    let mut constraints: Vec<(usize, usize, ConstraintKind)> = Vec::new();
    let mut named_edge_chains: Vec<(String, Vec<usize>)> = Vec::new();
    let mut refinement_bands: Vec<RefinementBand> = Vec::new();

    // Add internal-line refinement bands upfront so boundary sampling respects them too
    for rf in &spec.local_refinements {
        let target_h = (rf.target_particle_distance_mm as f64 * 1e-3).max(0.001);
        let band_w = (rf.band_width_mm as f64 * 1e-3).max(target_h);
        if let Some(il) = spec.internal_lines.iter().find(|l| l.id == rf.edge_or_line) {
            for w in il.points_2d.windows(2) {
                refinement_bands.push(RefinementBand {
                    a: [w[0][0] as f64, w[0][1] as f64],
                    b: [w[1][0] as f64, w[1][1] as f64],
                    target_h,
                    band_w,
                });
            }
        }
    }

    let add_pt = |pts: &mut Vec<[f64; 2]>, p: [f64; 2]| -> usize {
        for (i, &q) in pts.iter().enumerate() {
            if dist2_f64(p, q) < 1e-14 {
                return i;
            }
        }
        let idx = pts.len();
        pts.push(p);
        idx
    };

    // 1. Acquire outer Sew Line boundary (either direct Parametric Curve B-Rep or outer_loop polyline)
    let outer_ccw: Vec<[f64; 2]>;

    if should_use_brep_sampling(spec, base_h_m) {
        let sampled = sample_brep_boundary(spec, base_h_m, &refinement_bands, &internal_pts_f64)?;
        let outer_f32: Vec<[f32; 2]> = sampled
            .outer_loop
            .iter()
            .map(|&[x, y]| [x as f32, y as f32])
            .collect();
        validate_outer_and_holes(&spec.id, &outer_f32, &spec.holes)?;

        // Add curve-edge refinement bands from sampled B-Rep polylines
        for rf in &spec.local_refinements {
            let target_h = (rf.target_particle_distance_mm as f64 * 1e-3).max(0.001);
            let band_w = (rf.band_width_mm as f64 * 1e-3).max(target_h);
            if let Some(poly) = sampled.edge_polylines.get(&rf.edge_or_line) {
                for w in poly.windows(2) {
                    refinement_bands.push(RefinementBand {
                        a: w[0],
                        b: w[1],
                        target_h,
                        band_w,
                    });
                }
            }
        }

        let mut loop_pts = sampled.outer_loop;
        let reversed = signed_area_f64(&loop_pts) < 0.0;
        let n_loop = loop_pts.len();
        if reversed {
            loop_pts.reverse();
        }
        outer_ccw = loop_pts;

        // Add sampled B-Rep boundary vertices & edges directly
        let mut loop_to_mesh: Vec<usize> = Vec::with_capacity(n_loop);
        for &p in &outer_ccw {
            loop_to_mesh.push(add_pt(&mut points, p));
        }
        for i in 0..n_loop {
            constraints.push((
                loop_to_mesh[i],
                loop_to_mesh[(i + 1) % n_loop],
                ConstraintKind::Outer,
            ));
        }

        for (name, chain) in sampled.named_edge_loops {
            let mapped: Vec<usize> = chain
                .into_iter()
                .map(|orig_i| {
                    let ccw_i = if reversed { n_loop - 1 - orig_i } else { orig_i };
                    loop_to_mesh[ccw_i]
                })
                .collect();
            named_edge_chains.push((name, mapped));
        }
    } else {
        validate_outer_and_holes(&spec.id, &spec.outer_loop, &spec.holes)?;

        // Add polyline named-edge refinement bands
        for rf in &spec.local_refinements {
            let target_h = (rf.target_particle_distance_mm as f64 * 1e-3).max(0.001);
            let band_w = (rf.band_width_mm as f64 * 1e-3).max(target_h);
            if let Some(ne) = spec.named_edges.iter().find(|e| e.name == rf.edge_or_line) {
                for w in ne.vertex_indices.windows(2) {
                    let a = spec.outer_loop[w[0]];
                    let b = spec.outer_loop[w[1]];
                    refinement_bands.push(RefinementBand {
                        a: [a[0] as f64, a[1] as f64],
                        b: [b[0] as f64, b[1] as f64],
                        target_h,
                        band_w,
                    });
                }
            }
        }

        let mut outer_f64: Vec<[f64; 2]> = spec
            .outer_loop
            .iter()
            .map(|&[x, y]| [x as f64, y as f64])
            .collect();
        let outer_reversed = signed_area_f64(&outer_f64) < 0.0;
        if outer_reversed {
            outer_f64.reverse();
        }
        let n_outer = outer_f64.len();
        outer_ccw = outer_f64.clone();

        // Map notch parameters `u in [0, 1]` on polyline `named_edges` to exact split anchors on outer segments
        let mut notch_anchors: Vec<Vec<f64>> = vec![Vec::new(); n_outer];
        for notch in &spec.notches {
            if let Some(ne) = spec.named_edges.iter().find(|e| e.name == notch.edge) {
                let mut seg_lens: Vec<(usize, usize, f64)> = Vec::new();
                let mut total_len = 0.0_f64;
                for w in ne.vertex_indices.windows(2) {
                    let a = [
                        spec.outer_loop[w[0]][0] as f64,
                        spec.outer_loop[w[0]][1] as f64,
                    ];
                    let b = [
                        spec.outer_loop[w[1]][0] as f64,
                        spec.outer_loop[w[1]][1] as f64,
                    ];
                    let l = dist_f64(a, b);
                    seg_lens.push((w[0], w[1], l));
                    total_len += l;
                }
                if total_len > 1e-10 {
                    let target_s = (notch.u.clamp(0.0, 1.0) as f64) * total_len;
                    let mut acc = 0.0_f64;
                    for (orig_u, orig_v, l) in seg_lens {
                        if acc + l >= target_s - 1e-12 && l > 1e-12 {
                            let local_t = ((target_s - acc) / l).clamp(0.0, 1.0);
                            let idx0 = if outer_reversed {
                                n_outer - 1 - orig_u
                            } else {
                                orig_u
                            };
                            let idx1 = if outer_reversed {
                                n_outer - 1 - orig_v
                            } else {
                                orig_v
                            };
                            if (idx0 + 1) % n_outer == idx1 {
                                notch_anchors[idx0].push(local_t);
                            } else if (idx1 + 1) % n_outer == idx0 {
                                notch_anchors[idx1].push(1.0 - local_t);
                            }
                            break;
                        }
                        acc += l;
                    }
                }
            }
        }

        // Subdivide outer boundary loop with exact notch and internal-line split anchors
        let mut outer_edge_chains: Vec<Vec<usize>> = Vec::with_capacity(n_outer);
        for i in 0..n_outer {
            let a = outer_f64[i];
            let b = outer_f64[(i + 1) % n_outer];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let seg_h = local_h_at(mid, base_h_m, &refinement_bands);
            let len = dist_f64(a, b);

            let mut anchors: Vec<f64> = vec![0.0, 1.0];
            anchors.extend(notch_anchors[i].iter().copied());
            if len > 1e-8 {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len2 = dx * dx + dy * dy;
                for &ip in &internal_pts_f64 {
                    if point_to_segment_dist_f64(ip, a, b) < 2e-4 {
                        let t = ((ip[0] - a[0]) * dx + (ip[1] - a[1]) * dy) / len2;
                        if t > 1e-5 && t < 1.0 - 1e-5 {
                            anchors.push(t);
                        }
                    }
                }
                anchors.sort_by(|x, y| x.total_cmp(y));
                anchors.dedup_by(|x, y| (*x - *y).abs() < 1e-5);
            }

            let mut chain = Vec::new();
            for span in anchors.windows(2) {
                let t0 = span[0];
                let t1 = span[1];
                let sub_len = len * (t1 - t0);
                let divs = (sub_len / seg_h).ceil().max(1.0) as usize;
                let start_s = usize::from(!chain.is_empty());
                for s in start_s..=divs {
                    let t = t0 + (t1 - t0) * (s as f64 / divs as f64);
                    let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                    let vi = add_pt(&mut points, p);
                    chain.push(vi);
                }
            }
            for w in chain.windows(2) {
                constraints.push((w[0], w[1], ConstraintKind::Outer));
            }
            outer_edge_chains.push(chain);
        }

        // Build named edge vertex chains
        for ne in &spec.named_edges {
            let mut verts: Vec<usize> = Vec::new();
            for w in ne.vertex_indices.windows(2) {
                let idx0 = if outer_reversed {
                    n_outer - 1 - w[0]
                } else {
                    w[0]
                };
                let idx1 = if outer_reversed {
                    n_outer - 1 - w[1]
                } else {
                    w[1]
                };
                if (idx0 + 1) % n_outer == idx1 {
                    for &vi in &outer_edge_chains[idx0] {
                        if verts.last().copied() != Some(vi) {
                            verts.push(vi);
                        }
                    }
                } else if (idx1 + 1) % n_outer == idx0 {
                    for &vi in outer_edge_chains[idx1].iter().rev() {
                        if verts.last().copied() != Some(vi) {
                            verts.push(vi);
                        }
                    }
                }
            }
            named_edge_chains.push((ne.name.clone(), verts));
        }
    }

    // 2. Orient holes CW and subdivide hole boundaries
    let holes_cw: Vec<Vec<[f64; 2]>> = spec
        .holes
        .iter()
        .map(|h| {
            let mut hc: Vec<[f64; 2]> = h.iter().map(|&[x, y]| [x as f64, y as f64]).collect();
            if signed_area_f64(&hc) > 0.0 {
                hc.reverse();
            }
            hc
        })
        .collect();

    for hole in &holes_cw {
        let nh = hole.len();
        for i in 0..nh {
            let a = hole[i];
            let b = hole[(i + 1) % nh];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let seg_h = local_h_at(mid, base_h_m, &refinement_bands);
            let len = dist_f64(a, b);

            let mut anchors: Vec<f64> = vec![0.0, 1.0];
            if len > 1e-8 {
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len2 = dx * dx + dy * dy;
                for &ip in &internal_pts_f64 {
                    if point_to_segment_dist_f64(ip, a, b) < 2e-4 {
                        let t = ((ip[0] - a[0]) * dx + (ip[1] - a[1]) * dy) / len2;
                        if t > 1e-5 && t < 1.0 - 1e-5 {
                            anchors.push(t);
                        }
                    }
                }
                anchors.sort_by(|x, y| x.total_cmp(y));
                anchors.dedup_by(|x, y| (*x - *y).abs() < 1e-5);
            }

            let mut prev = add_pt(&mut points, a);
            for span in anchors.windows(2) {
                let t0 = span[0];
                let t1 = span[1];
                let sub_len = len * (t1 - t0);
                let divs = (sub_len / seg_h).ceil().max(1.0) as usize;
                for s in 1..=divs {
                    let t = t0 + (t1 - t0) * (s as f64 / divs as f64);
                    let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                    let cur = add_pt(&mut points, p);
                    constraints.push((prev, cur, ConstraintKind::Hole));
                    prev = cur;
                }
            }
        }
    }

    // 3. Subdivide internal lines as conformal constrained chains
    let mut internal_line_chains: Vec<(String, Vec<usize>)> = Vec::new();
    for il in &spec.internal_lines {
        let mut chain: Vec<usize> = Vec::new();
        for w in il.points_2d.windows(2) {
            let a = [w[0][0] as f64, w[0][1] as f64];
            let b = [w[1][0] as f64, w[1][1] as f64];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let seg_h = local_h_at(mid, base_h_m, &refinement_bands);
            let divs = (dist_f64(a, b) / seg_h).ceil().max(1.0) as usize;
            let mut prev = add_pt(&mut points, a);
            if chain.last().copied() != Some(prev) {
                chain.push(prev);
            }
            for s in 1..=divs {
                let t = s as f64 / divs as f64;
                let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                let cur = add_pt(&mut points, p);
                constraints.push((prev, cur, ConstraintKind::Internal));
                if chain.last().copied() != Some(cur) {
                    chain.push(cur);
                }
                prev = cur;
            }
        }
        internal_line_chains.push((il.id.clone(), chain));
    }

    // 4. For QuadAligned mode, build safe grain-aligned interior quad grid strictly clearing
    //    all outer/hole/internal-line constraints and fine refinement bands.
    let mut quads: Vec<[usize; 4]> = Vec::new();
    if spec.mesh_mode == MeshMode::QuadAligned {
        let pslg_segs: Vec<([f64; 2], [f64; 2])> = constraints
            .iter()
            .map(|&(u, v, _)| (points[u], points[v]))
            .collect();

        let in_domain = |p: [f64; 2]| -> bool {
            point_in_polygon_f64(p, &outer_ccw)
                && !holes_cw.iter().any(|h| point_in_polygon_f64(p, h))
        };
        let min_dist_to_pslg = |p: [f64; 2]| -> f64 {
            pslg_segs
                .iter()
                .map(|&(a, b)| point_to_segment_dist_f64(p, a, b))
                .fold(f64::INFINITY, f64::min)
        };
        let seg_crosses_pslg = |a: [f64; 2], b: [f64; 2]| -> bool {
            pslg_segs
                .iter()
                .any(|&(c, d)| segment_intersection_strict_f64(a, b, c, d).is_some())
        };

        let grain_rad = (spec.grain_deg as f64).to_radians();
        let cos_g = grain_rad.cos();
        let sin_g = grain_rad.sin();
        let to_grain = |p: [f64; 2]| -> [f64; 2] {
            [p[0] * cos_g + p[1] * sin_g, -p[0] * sin_g + p[1] * cos_g]
        };
        let from_grain = |g: [f64; 2]| -> [f64; 2] {
            [g[0] * cos_g - g[1] * sin_g, g[0] * sin_g + g[1] * cos_g]
        };

        let mut min_u = f64::INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &p in &outer_ccw {
            let g = to_grain(p);
            min_u = min_u.min(g[0]);
            min_v = min_v.min(g[1]);
            max_u = max_u.max(g[0]);
            max_v = max_v.max(g[1]);
        }

        let nu = ((max_u - min_u) / base_h_m).ceil().max(1.0) as i32;
        let nv = ((max_v - min_v) / base_h_m).ceil().max(1.0) as i32;
        let clearance = 0.55 * base_h_m;

        // First collect valid grid nodes (without inserting into `points` yet so stray non-quad nodes are omitted)
        let mut grid_pts: HashMap<(i32, i32), [f64; 2]> = HashMap::new();
        for iv in 0..=nv {
            for iu in 0..=nu {
                let gu = min_u + (iu as f64) * base_h_m;
                let gv = min_v + (iv as f64) * base_h_m;
                let p = from_grain([gu, gv]);
                if in_domain(p)
                    && local_h_at(p, base_h_m, &refinement_bands) >= 0.85 * base_h_m
                    && min_dist_to_pslg(p) >= clearance
                {
                    grid_pts.insert((iu, iv), p);
                }
            }
        }

        // Identify completely clean quad cells and insert only vertices used by valid quads
        let mut grid_to_idx: HashMap<(i32, i32), usize> = HashMap::new();
        for iv in 0..nv {
            for iu in 0..nu {
                let keys = [(iu, iv), (iu + 1, iv), (iu + 1, iv + 1), (iu, iv + 1)];
                let (Some(&p00), Some(&p10), Some(&p11), Some(&p01)) = (
                    grid_pts.get(&keys[0]),
                    grid_pts.get(&keys[1]),
                    grid_pts.get(&keys[2]),
                    grid_pts.get(&keys[3]),
                ) else {
                    continue;
                };
                let c = [
                    0.25 * (p00[0] + p10[0] + p11[0] + p01[0]),
                    0.25 * (p00[1] + p10[1] + p11[1] + p01[1]),
                ];
                if !in_domain(c) || min_dist_to_pslg(c) < 0.45 * base_h_m {
                    continue;
                }
                let edges = [
                    (p00, p10),
                    (p10, p11),
                    (p11, p01),
                    (p01, p00),
                    (p00, p11),
                    (p10, p01),
                ];
                let clean = edges.iter().all(|&(ea, eb)| {
                    let mid = [0.5 * (ea[0] + eb[0]), 0.5 * (ea[1] + eb[1])];
                    in_domain(mid)
                        && min_dist_to_pslg(mid) >= 0.45 * base_h_m
                        && !seg_crosses_pslg(ea, eb)
                });
                if !clean {
                    continue;
                }

                let mut qv = [0usize; 4];
                for (slot, (&gk, pt)) in qv
                    .iter_mut()
                    .zip(keys.iter().zip([p00, p10, p11, p01]))
                {
                    *slot = *grid_to_idx.entry(gk).or_insert_with(|| add_pt(&mut points, pt));
                }
                quads.push(qv);
            }
        }
    }

    // 5. Run Ruppert-refined Constrained Delaunay Triangulation + Smoothing
    let area_est = signed_area_f64(&outer_ccw).abs().max(1e-4);
    let min_h_est = refinement_bands
        .iter()
        .map(|b| b.target_h)
        .fold(base_h_m, f64::min)
        .max(0.001);
    let budget = ((area_est / (0.20 * min_h_est * min_h_est)) as usize).clamp(3_000, 16_000);

    let cfg = RuppertConfig {
        base_h_m,
        min_angle_deg: if spec.mesh_mode == MeshMode::QuadAligned {
            21.0
        } else {
            23.0
        },
        max_edge_ratio: 1.75,
        encroach_min_seg_ratio: 0.25,
        acute_min_seg_ratio: 0.20,
        acute_corner_deg: 35.0,
        max_steiner_points: budget,
        smoothing_passes: 5,
        is_quad_mode: spec.mesh_mode == MeshMode::QuadAligned,
    };

    let out = run_ruppert_cdt(
        points,
        constraints,
        named_edge_chains,
        internal_line_chains,
        quads,
        &outer_ccw,
        &holes_cw,
        &refinement_bands,
        &cfg,
    )
    .map_err(|reason| MeshError::TriangulationFailed {
        panel: spec.id.clone(),
        reason,
    })?;

    let triangles_u32: Vec<[u32; 3]> = out
        .triangles
        .iter()
        .map(|&[a, b, c]| [a as u32, b as u32, c as u32])
        .collect();
    let tri_zone_mods: Vec<TriangleZoneMod> = out
        .triangles
        .iter()
        .map(|&[a, b, c]| {
            let centroid = [
                (out.points[a][0] + out.points[b][0] + out.points[c][0]) / 3.0,
                (out.points[a][1] + out.points[b][1] + out.points[c][1]) / 3.0,
            ];
            eval_zone_mod(centroid, &spec.zones)
        })
        .collect();
    let pos_3d: Vec<[f32; 3]> = out.points.iter().map(|&[u, v]| [u, v, 0.0]).collect();

    let mut named_edge_verts: HashMap<String, Vec<u32>> = HashMap::new();
    for (name, chain) in out.named_edge_chains {
        named_edge_verts.insert(name, chain.into_iter().map(|v| v as u32).collect());
    }

    let mut internal_line_verts: HashMap<String, Vec<u32>> = HashMap::new();
    let mut internal_line_vertices: HashMap<String, Vec<usize>> = HashMap::new();
    for (id, chain) in out.internal_line_chains {
        internal_line_verts.insert(id.clone(), chain.iter().map(|&v| v as u32).collect());
        internal_line_vertices.insert(id, chain);
    }

    let mut internal_line_folds: HashMap<String, (f32, f32)> = HashMap::new();
    for il in &spec.internal_lines {
        if il.fold_strength > 0.0 || il.fold_angle_deg.is_some() {
            internal_line_folds.insert(
                il.id.clone(),
                (il.effective_fold_angle_deg(), il.fold_strength),
            );
        }
    }

    Ok(PanelMesh {
        panel_id: spec.id.clone(),
        fabric: spec.fabric.clone(),
        layer: spec.layer,
        grain_deg: spec.grain_deg,
        mesh_mode: spec.mesh_mode,
        uv: out.points,
        pos_3d,
        triangles: triangles_u32,
        quads: out.quads,
        tri_zone_mods,
        named_edge_verts,
        internal_line_verts,
        internal_line_vertices,
        hole_count: holes_cw.len(),
        frozen: spec.frozen,
        strengthened: spec.strengthened,
        strengthen_scale: spec.strengthen_scale,
        deactivated: spec.deactivated,
        deactivate_sewing: spec.deactivate_sewing,
        solidify_strength: spec.solidify_strength,
        solidify_angle_strength: spec.solidify_angle_strength,
        shrinkage_warp: spec.shrinkage_warp,
        shrinkage_weft: spec.shrinkage_weft,
        thickness_mm: spec.thickness_mm,
        internal_line_folds,
    })
}

/// Mesh a batch of garment panels in parallel across all CPU threads via `rayon`.
pub fn mesh_panels_parallel(specs: &[PanelSpecV2]) -> Result<Vec<PanelMesh>, MeshError> {
    specs.par_iter().map(mesh_panel).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep_sample::eval_curve_at_arc_u;
    use garment_ir::{
        AnchorPoint2D, CurveEdge, CurveSegmentKind, InternalLine, LocalRefinement, LocalZoneKind,
        NamedEdge, NotchShape, NotchSpec,
    };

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
            holes: vec![],
            internal_lines: vec![],
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
            ..Default::default()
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
            ..Default::default()
        };
        let mesh = mesh_panel(&p).expect("concave panel with 2 holes should mesh");
        let q = inspect_mesh_quality(&mesh);
        assert_eq!(mesh.hole_count, 2);
        assert_eq!(mesh.inverted_triangle_count(), 0);
        // Planar mesh with 2 holes: Euler characteristic V - E + F = 1 - 2 = -1
        assert_eq!(mesh.euler_characteristic(), -1);
        assert_eq!(q.euler_characteristic, -1);
        assert_eq!(q.sliver_count_lt_10deg, 0);
        assert!(q.min_angle_deg >= 20.0, "min_angle={}", q.min_angle_deg);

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
        let bonded = mesh
            .tri_zone_mods
            .iter()
            .filter(|m| m.bend_scale > 2.5)
            .count();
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
        let q = inspect_mesh_quality(&mesh);
        assert_eq!(mesh.inverted_triangle_count(), 0);
        assert_eq!(mesh.euler_characteristic(), 1);
        assert!(!mesh.quads.is_empty(), "expected interior grain-aligned quads");
        assert!(q.min_angle_deg >= 15.0, "min_angle={}", q.min_angle_deg);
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
        assert!(matches!(
            mesh_panel(&nan_p),
            Err(MeshError::NonFinite { .. })
        ));

        // Degenerate 2-point loop
        let mut deg = rect_panel("deg", 0.2, 0.2, 20.0, MeshMode::Tri);
        deg.outer_loop = vec![[0.0, 0.0], [0.2, 0.0]];
        assert!(matches!(
            mesh_panel(&deg),
            Err(MeshError::DegenerateLoop { .. })
        ));
    }

    #[test]
    fn curved_bodice_armhole_bezier_deep_v_dart_and_princess_line() {
        // Realistic front bodice block defined purely via Parametric Curve B-Rep:
        // - Deep V-shaped waist dart (depth 13 cm, mouth 4 cm)
        // - CubicBezier armhole curve
        // - QuadraticBezier side shaping
        // - Circular Arc neckline (DXF bulge)
        // - Internal princess seam line from shoulder through bust to dart apex
        // - Armhole notch at u = 0.45
        let armhole_curve = CurveSegmentKind::CubicBezier {
            ctrl1: [0.21, 0.26],
            ctrl2: [0.19, 0.35],
        };
        let panel = PanelSpecV2 {
            id: "front_bodice_brep".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 18.0,
            mesh_mode: MeshMode::Tri,
            outer_loop: vec![], // Directly sampled from curve_edges B-Rep
            anchors: vec![
                AnchorPoint2D { id: "cf_waist".into(), pos: [0.00, 0.00], corner: true },
                AnchorPoint2D { id: "dart_left".into(), pos: [0.09, 0.00], corner: true },
                AnchorPoint2D { id: "dart_apex".into(), pos: [0.11, 0.13], corner: true },
                AnchorPoint2D { id: "dart_right".into(), pos: [0.13, 0.00], corner: true },
                AnchorPoint2D { id: "side_waist".into(), pos: [0.25, 0.00], corner: true },
                AnchorPoint2D { id: "side_arm".into(), pos: [0.27, 0.24], corner: true },
                AnchorPoint2D { id: "shoulder_outer".into(), pos: [0.18, 0.43], corner: true },
                AnchorPoint2D { id: "shoulder_neck".into(), pos: [0.075, 0.455], corner: true },
                AnchorPoint2D { id: "cf_neck".into(), pos: [0.00, 0.38], corner: true },
            ],
            curve_edges: vec![
                CurveEdge {
                    id: "e_waist_l".into(),
                    name: "waist_left".into(),
                    start_anchor: "cf_waist".into(),
                    end_anchor: "dart_left".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 10.0,
                },
                CurveEdge {
                    id: "e_dart_l".into(),
                    name: "dart_leg_left".into(),
                    start_anchor: "dart_left".into(),
                    end_anchor: "dart_apex".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "e_dart_r".into(),
                    name: "dart_leg_right".into(),
                    start_anchor: "dart_apex".into(),
                    end_anchor: "dart_right".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
                CurveEdge {
                    id: "e_waist_r".into(),
                    name: "waist_right".into(),
                    start_anchor: "dart_right".into(),
                    end_anchor: "side_waist".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 10.0,
                },
                CurveEdge {
                    id: "e_side".into(),
                    name: "side_seam".into(),
                    start_anchor: "side_waist".into(),
                    end_anchor: "side_arm".into(),
                    curve: CurveSegmentKind::QuadraticBezier {
                        ctrl: [0.268, 0.12],
                    },
                    seam_allowance_mm: 12.0,
                },
                CurveEdge {
                    id: "e_armhole".into(),
                    name: "armhole".into(),
                    start_anchor: "side_arm".into(),
                    end_anchor: "shoulder_outer".into(),
                    curve: armhole_curve.clone(),
                    seam_allowance_mm: 10.0,
                },
                CurveEdge {
                    id: "e_shoulder".into(),
                    name: "shoulder".into(),
                    start_anchor: "shoulder_outer".into(),
                    end_anchor: "shoulder_neck".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 10.0,
                },
                CurveEdge {
                    id: "e_neckline".into(),
                    name: "neckline".into(),
                    start_anchor: "shoulder_neck".into(),
                    end_anchor: "cf_neck".into(),
                    // Negative bulge bows inward toward center-lower torso
                    curve: CurveSegmentKind::Arc { bulge: -0.22 },
                    seam_allowance_mm: 8.0,
                },
                CurveEdge {
                    id: "e_cf".into(),
                    name: "center_front".into(),
                    start_anchor: "cf_neck".into(),
                    end_anchor: "cf_waist".into(),
                    curve: CurveSegmentKind::Line,
                    seam_allowance_mm: 0.0,
                },
            ],
            notches: vec![NotchSpec {
                id: "armhole_front_notch".into(),
                edge: "armhole".into(),
                u: 0.45,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::Slit,
            }],
            internal_lines: vec![InternalLine {
                id: "princess_line".into(),
                points_2d: vec![
                    [0.1275, 0.4425], // Midpoint of shoulder seam
                    [0.125, 0.30],    // Upper bust
                    [0.115, 0.21],    // Bust apex
                    [0.11, 0.13],     // Meets dart apex exactly
                ],
                fold_angle_deg: None,
                fold_strength: 0.0,
            }],
            ..Default::default()
        };

        let mesh = mesh_panel(&panel).expect("curved bodice B-Rep panel should mesh cleanly");
        let q = inspect_mesh_quality(&mesh);

        eprintln!(
            "[bodice_brep] V={} F={} min_ang={:.2} max_ang={:.2} slivers<10={} slivers<20={} max_ar={:.2} euler={} conformal={}",
            q.vertex_count,
            q.triangle_count,
            q.min_angle_deg,
            q.max_angle_deg,
            q.sliver_count_lt_10deg,
            q.sliver_count_lt_20deg,
            q.max_aspect_ratio,
            q.euler_characteristic,
            q.internal_lines_conformal
        );

        assert_eq!(mesh.inverted_triangle_count(), 0);
        assert_eq!(q.euler_characteristic, 1);
        assert_eq!(q.sliver_count_lt_10deg, 0);
        assert!(
            q.min_angle_deg >= 20.0,
            "expected min_angle_deg >= 20.0, got {:.3}",
            q.min_angle_deg
        );
        assert!(
            q.internal_lines_conformal,
            "princess internal line must be 100% represented by conformal mesh edges"
        );

        // Verify internal line chain populated & conformal
        let chain = mesh
            .internal_line_vertex_chain("princess_line")
            .expect("princess_line vertex chain should exist");
        assert!(chain.len() >= 10, "expected subdivided princess line chain");
        assert_eq!(chain.len(), mesh.internal_line_verts["princess_line"].len());

        // Verify exact armhole notch coordinate exists on armhole named edge
        let expected_notch = eval_curve_at_arc_u([0.27, 0.24], [0.18, 0.43], &armhole_curve, 0.45);
        let armhole_verts = &mesh.named_edge_verts["armhole"];
        assert!(armhole_verts.len() >= 8);
        let min_notch_err = armhole_verts
            .iter()
            .map(|&vi| {
                let p = mesh.uv[vi as usize];
                dist_f64([p[0] as f64, p[1] as f64], expected_notch)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_notch_err < 1e-5,
            "expected exact armhole notch vertex within 1e-5 m, got err={min_notch_err}"
        );
    }

    #[test]
    fn concave_panel_with_hole_local_refinement_and_notches() {
        // Concave U-neck panel with a central cutout hole, local refinement band on neckline,
        // and two exact notches on boundary edges.
        let panel = PanelSpecV2 {
            id: "concave_hole_notch".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 24.0,
            mesh_mode: MeshMode::Tri,
            outer_loop: vec![
                [0.00, 0.00], // 0
                [0.36, 0.00], // 1
                [0.36, 0.44], // 2
                [0.24, 0.44], // 3
                [0.18, 0.36], // 4 (concave neck dip)
                [0.12, 0.44], // 5
                [0.00, 0.44], // 6
            ],
            named_edges: vec![
                NamedEdge {
                    name: "hem".into(),
                    vertex_indices: vec![0, 1],
                },
                NamedEdge {
                    name: "side_right".into(),
                    vertex_indices: vec![1, 2],
                },
                NamedEdge {
                    name: "neckline".into(),
                    vertex_indices: vec![3, 4, 5],
                },
                NamedEdge {
                    name: "side_left".into(),
                    vertex_indices: vec![6, 0],
                },
            ],
            holes: vec![vec![
                [0.12, 0.12],
                [0.24, 0.12],
                [0.24, 0.24],
                [0.12, 0.24],
            ]],
            local_refinements: vec![LocalRefinement {
                edge_or_line: "neckline".into(),
                target_particle_distance_mm: 10.0,
                band_width_mm: 45.0,
            }],
            notches: vec![
                NotchSpec {
                    id: "hem_center".into(),
                    edge: "hem".into(),
                    u: 0.37, // Non-grid fraction: [0.37 * 0.36, 0.0] = [0.1332, 0.0]
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 1,
                    shape: NotchShape::VNotch,
                },
                NotchSpec {
                    id: "side_balance".into(),
                    edge: "side_right".into(),
                    u: 0.63, // Non-grid fraction: [0.36, 0.63 * 0.44] = [0.36, 0.2772]
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 1,
                    shape: NotchShape::Slit,
                },
            ],
            ..Default::default()
        };

        let mesh = mesh_panel(&panel).expect("concave panel with hole, refinement, notches");
        let q = inspect_mesh_quality(&mesh);

        eprintln!(
            "[concave_hole_notch] V={} F={} min_ang={:.2} max_ang={:.2} slivers<10={} slivers<20={} max_ar={:.2} euler={}",
            q.vertex_count,
            q.triangle_count,
            q.min_angle_deg,
            q.max_angle_deg,
            q.sliver_count_lt_10deg,
            q.sliver_count_lt_20deg,
            q.max_aspect_ratio,
            q.euler_characteristic
        );

        assert_eq!(mesh.hole_count, 1);
        assert_eq!(mesh.inverted_triangle_count(), 0);
        // Planar mesh with 1 hole: V - E + F = 1 - 1 = 0
        assert_eq!(q.euler_characteristic, 0);
        assert_eq!(q.sliver_count_lt_10deg, 0);
        assert!(
            q.min_angle_deg >= 20.0,
            "expected min_angle_deg >= 20.0, got {:.3}",
            q.min_angle_deg
        );

        // Verify exact notch coordinates exist as boundary vertices on their respective named edges
        let expected_hem_notch = [0.37_f64 * 0.36, 0.0];
        let hem_err = mesh.named_edge_verts["hem"]
            .iter()
            .map(|&vi| {
                let p = mesh.uv[vi as usize];
                dist_f64([p[0] as f64, p[1] as f64], expected_hem_notch)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            hem_err < 1e-5,
            "hem notch must exist as an exact boundary vertex, got err={hem_err}"
        );

        let expected_side_notch = [0.36_f64, 0.63 * 0.44];
        let side_err = mesh.named_edge_verts["side_right"]
            .iter()
            .map(|&vi| {
                let p = mesh.uv[vi as usize];
                dist_f64([p[0] as f64, p[1] as f64], expected_side_notch)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            side_err < 1e-5,
            "side_right notch must exist as an exact boundary vertex, got err={side_err}"
        );

        // Verify neckline local refinement produced denser sampling
        assert!(
            mesh.named_edge_verts["neckline"].len() >= 18,
            "expected dense refined neckline vertices, got {}",
            mesh.named_edge_verts["neckline"].len()
        );
    }

    #[test]
    fn quad_aligned_bias_cut_45_deg() {
        let mut p = rect_panel("bias_slip_panel", 0.36, 0.44, 24.0, MeshMode::QuadAligned);
        p.grain_deg = 45.0;
        p.internal_lines.push(InternalLine {
            id: "bias_seam_guide".into(),
            points_2d: vec![[0.06, 0.12], [0.30, 0.32]],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });

        let mesh = mesh_panel(&p).expect("bias-cut 45 deg QuadAligned panel should mesh cleanly");
        let q = inspect_mesh_quality(&mesh);

        eprintln!(
            "[quad_bias_45] V={} F={} Q={} min_ang={:.2} max_ang={:.2} slivers<10={} slivers<20={} max_ar={:.2} euler={} conformal={}",
            q.vertex_count,
            q.triangle_count,
            mesh.quads.len(),
            q.min_angle_deg,
            q.max_angle_deg,
            q.sliver_count_lt_10deg,
            q.sliver_count_lt_20deg,
            q.max_aspect_ratio,
            q.euler_characteristic,
            q.internal_lines_conformal
        );

        assert_eq!(mesh.inverted_triangle_count(), 0);
        assert_eq!(q.euler_characteristic, 1);
        assert_eq!(q.sliver_count_lt_10deg, 0);
        assert!(
            q.min_angle_deg >= 15.0,
            "expected QuadAligned min_angle_deg >= 15.0, got {:.3}",
            q.min_angle_deg
        );
        assert!(
            q.internal_lines_conformal,
            "internal line in QuadAligned panel must remain conformal"
        );
        assert!(
            !mesh.quads.is_empty(),
            "expected grain-aligned interior quads at 45 deg bias"
        );

        // Verify interior quads are rotated at ~45 deg to panel axes
        let q0 = mesh.quads[0];
        let p0 = mesh.uv[q0[0] as usize];
        let p1 = mesh.uv[q0[1] as usize];
        let dx = (p1[0] - p0[0]).abs();
        let dy = (p1[1] - p0[1]).abs();
        assert!(
            (dx - dy).abs() < 1e-3 && dx > 0.01,
            "expected 45-degree grain-aligned quad edge, got dx={dx}, dy={dy}"
        );
    }

    #[test]
    fn acute_corner_guard_terminates_cleanly_without_sliver_blowup() {
        // Pointed collar panel with an explicit ~18.4 deg acute tip at (0.30, 0.05)
        let panel = PanelSpecV2 {
            id: "sharp_collar_tip".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 18.0,
            mesh_mode: MeshMode::Tri,
            outer_loop: vec![
                [0.00, 0.00],
                [0.30, 0.05], // ~18.4 deg acute tip
                [0.00, 0.10],
            ],
            ..Default::default()
        };
        let mesh = mesh_panel(&panel).expect("sharp acute corner panel should terminate cleanly");
        let q = inspect_mesh_quality(&mesh);
        eprintln!(
            "[acute_collar] V={} F={} min_ang={:.2} max_ang={:.2} slivers<10={} euler={}",
            q.vertex_count,
            q.triangle_count,
            q.min_angle_deg,
            q.max_angle_deg,
            q.sliver_count_lt_10deg,
            q.euler_characteristic
        );
        assert_eq!(mesh.inverted_triangle_count(), 0);
        assert_eq!(q.euler_characteristic, 1);
        assert_eq!(q.sliver_count_lt_10deg, 0);
        assert!(q.vertex_count < 2000, "acute corner guard must prevent runaway splitting");
    }

    #[test]
    fn crossing_internal_lines_and_quad_aligned_with_hole() {
        // 1. Tri mode with two crossing internal lines + hole
        let mut p_tri = rect_panel("cross_lines_tri", 0.36, 0.36, 20.0, MeshMode::Tri);
        p_tri.holes.push(vec![
            [0.22, 0.22],
            [0.30, 0.22],
            [0.30, 0.30],
            [0.22, 0.30],
        ]);
        p_tri.internal_lines.push(InternalLine {
            id: "diag_a".into(),
            points_2d: vec![[0.04, 0.04], [0.20, 0.20]],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });
        p_tri.internal_lines.push(InternalLine {
            id: "diag_b".into(),
            points_2d: vec![[0.04, 0.20], [0.20, 0.04]],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });
        let m_tri = mesh_panel(&p_tri).expect("crossing internal lines + hole should mesh");
        let q_tri = inspect_mesh_quality(&m_tri);
        eprintln!(
            "[cross_lines_tri] V={} F={} min_ang={:.2} slivers<10={} slivers<20={} euler={} conformal={}",
            q_tri.vertex_count,
            q_tri.triangle_count,
            q_tri.min_angle_deg,
            q_tri.sliver_count_lt_10deg,
            q_tri.sliver_count_lt_20deg,
            q_tri.euler_characteristic,
            q_tri.internal_lines_conformal
        );
        assert_eq!(m_tri.inverted_triangle_count(), 0);
        assert_eq!(q_tri.euler_characteristic, 0);
        assert_eq!(q_tri.sliver_count_lt_10deg, 0);
        assert!(q_tri.min_angle_deg >= 20.0, "min_ang={}", q_tri.min_angle_deg);
        assert!(q_tri.internal_lines_conformal);

        // 2. QuadAligned with hole + internal line + 30 deg grain
        let mut p_quad = rect_panel("quad_hole_line", 0.40, 0.40, 22.0, MeshMode::QuadAligned);
        p_quad.grain_deg = 30.0;
        p_quad.holes.push(vec![
            [0.24, 0.24],
            [0.32, 0.24],
            [0.32, 0.32],
            [0.24, 0.32],
        ]);
        p_quad.internal_lines.push(InternalLine {
            id: "pocket_stitch".into(),
            points_2d: vec![[0.06, 0.08], [0.18, 0.08], [0.18, 0.20]],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });
        let m_quad = mesh_panel(&p_quad).expect("QuadAligned with hole + internal line should mesh");
        let q_quad = inspect_mesh_quality(&m_quad);
        eprintln!(
            "[quad_hole_line] V={} F={} Q={} min_ang={:.2} slivers<10={} slivers<20={} euler={} conformal={}",
            q_quad.vertex_count,
            q_quad.triangle_count,
            m_quad.quads.len(),
            q_quad.min_angle_deg,
            q_quad.sliver_count_lt_10deg,
            q_quad.sliver_count_lt_20deg,
            q_quad.euler_characteristic,
            q_quad.internal_lines_conformal
        );
        assert_eq!(m_quad.inverted_triangle_count(), 0);
        assert_eq!(q_quad.euler_characteristic, 0);
        assert_eq!(q_quad.sliver_count_lt_10deg, 0);
        assert!(q_quad.min_angle_deg >= 15.0, "min_ang={}", q_quad.min_angle_deg);
        assert!(q_quad.internal_lines_conformal);
        assert!(!m_quad.quads.is_empty());
    }
}
