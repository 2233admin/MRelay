pub mod auto_sew;
pub use auto_sew::*;

use garment_ir::{
    BendConstraintPod, ButtonConstraintPod, EdgeRef, EdgeRemapEntry, EdgeTargetKind, ElasticSpec,
    InternalLine, PanelSpecV2, ReverseMode, SeamConstraintPod, SeamLineType, SeamSpecV2, SeamType,
    SublayerOrder, TopologyRemapReport, TrimSpec,
};
use garment_mesh::PanelMesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum SeamError {
    #[error("seam '{seam}' references unknown panel '{panel}'")]
    UnknownPanel { seam: String, panel: String },
    #[error("seam '{seam}' references unknown edge/line '{edge}' on panel '{panel}'")]
    UnknownEdge {
        seam: String,
        panel: String,
        edge: String,
    },
    #[error("edge chain for seam '{seam}' has fewer than 2 vertices")]
    DegenerateEdgeChain { seam: String },
    #[error("invalid seam spec: {0}")]
    InvalidSpec(String),
}

/// Deterministic conflict-free batch of constraint indices safe for parallel Gauss-Seidel (CPU rayon & CUDA).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ColorBatch {
    pub start: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColoredConstraints<T> {
    pub items: Vec<T>,
    pub batches: Vec<ColorBatch>,
}

/// Welsh-Powell greedy conflict-free graph coloring over arbitrary vertex-touching constraints.
/// Guarantees zero two constraints in the same `ColorBatch` share any vertex index.
pub fn color_constraints<T: Clone, F: Fn(&T) -> Vec<u32>>(
    constraints: Vec<T>,
    verts_fn: F,
) -> ColoredConstraints<T> {
    let n = constraints.len();
    if n == 0 {
        return ColoredConstraints {
            items: Vec::new(),
            batches: Vec::new(),
        };
    }
    let touch: Vec<Vec<u32>> = constraints.iter().map(&verts_fn).collect();
    let mut vert_to_c: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ci, vs) in touch.iter().enumerate() {
        for &v in vs {
            vert_to_c.entry(v).or_default().push(ci);
        }
    }

    // Order by descending conflict degree for compact color count
    let mut order: Vec<usize> = (0..n).collect();
    let degrees: Vec<usize> = touch
        .iter()
        .map(|vs| vs.iter().map(|v| vert_to_c[v].len()).sum())
        .collect();
    order.sort_by(|&a, &b| degrees[b].cmp(&degrees[a]).then(a.cmp(&b)));

    let mut color_of = vec![usize::MAX; n];
    let mut used_colors: HashSet<usize> = HashSet::new();
    let mut max_color = 0usize;

    for ci in order {
        used_colors.clear();
        for &v in &touch[ci] {
            for &other in &vert_to_c[&v] {
                let col = color_of[other];
                if col != usize::MAX {
                    used_colors.insert(col);
                }
            }
        }
        let mut c = 0usize;
        while used_colors.contains(&c) {
            c += 1;
        }
        color_of[ci] = c;
        if c > max_color {
            max_color = c;
        }
    }

    let num_colors = max_color + 1;
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_colors];
    for (ci, &col) in color_of.iter().enumerate() {
        buckets[col].push(ci);
    }

    let mut items = Vec::with_capacity(n);
    let mut batches = Vec::with_capacity(num_colors);
    for b in buckets {
        if b.is_empty() {
            continue;
        }
        let start = items.len();
        for ci in b {
            items.push(constraints[ci].clone());
        }
        batches.push(ColorBatch {
            start,
            count: items.len() - start,
        });
    }
    ColoredConstraints { items, batches }
}

/// Verify that no two constraints within any color batch share a vertex.
pub fn verify_zero_color_conflicts<T, F: Fn(&T) -> Vec<u32>>(
    colored: &ColoredConstraints<T>,
    verts_fn: F,
) -> usize {
    let mut conflicts = 0usize;
    for batch in &colored.batches {
        let mut seen: HashSet<u32> = HashSet::new();
        for item in &colored.items[batch.start..batch.start + batch.count] {
            let mut local_unique: HashSet<u32> = HashSet::new();
            for v in verts_fn(item) {
                local_unique.insert(v);
            }
            for v in local_unique {
                if !seen.insert(v) {
                    conflicts += 1;
                }
            }
        }
    }
    conflicts
}

/// Merged multi-panel vertex indexing map.
#[derive(Debug, Clone)]
pub struct GarmentPanelOffsets {
    pub panel_vertex_offsets: HashMap<String, u32>,
    pub panel_meshes: HashMap<String, PanelMesh>,
}

/// Compiled seam, elastic, tape, trim (Zipper/Piping/Puckering/Button), and cross-seam fold constraints.
#[derive(Debug, Clone, Default)]
pub struct CompiledSeams {
    pub seam_constraints: Vec<SeamConstraintPod>,
    pub seam_fold_bends: Vec<BendConstraintPod>,
    /// Pairs of global vertex indices scheduled to be topologically welded in stage-2 drape.
    pub weld_pairs: Vec<(u32, u32)>,
    /// Engaged physical button-buttonhole closure constraints.
    pub button_constraints: Vec<ButtonConstraintPod>,
    /// Per-vertex collision radius overrides (e.g. corded Piping trim).
    pub piping_radius_overrides: Vec<(u32, f32)>,
    /// Per-vertex extra linear mass (kg) from corded Piping or metal Zipper teeth.
    pub extra_vertex_mass_kg: Vec<(u32, f32)>,
}

/// Audit summary returned by `remap_topology_after_edit`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SeamRemapStats {
    pub seams_updated: usize,
    pub seams_split: usize,
    pub seams_removed: usize,
    pub elastics_updated: usize,
    pub trims_updated: usize,
    pub warnings: Vec<String>,
}

/// Resolve the ordered chain of local mesh vertices along a 2D `InternalLine` polyline
/// from `mesh.uv` within tolerance `<= 0.75 * particle_distance_m`, deduplicated and sorted
/// by projected arc-length `u in [0, 1]`.
pub fn resolve_internal_line_vertices(
    mesh: &PanelMesh,
    line: &InternalLine,
    particle_distance_mm: f32,
) -> Vec<u32> {
    let pts = &line.points_2d;
    if pts.len() < 2 || mesh.uv.is_empty() {
        return Vec::new();
    }

    let mut cum_len = vec![0.0_f32; pts.len()];
    for i in 1..pts.len() {
        let d = (pts[i][0] - pts[i - 1][0]).hypot(pts[i][1] - pts[i - 1][1]);
        cum_len[i] = cum_len[i - 1] + d;
    }
    let total_len = cum_len.last().copied().unwrap_or(0.0);
    if total_len < 1e-8 {
        return Vec::new();
    }

    let pd_m = (particle_distance_mm * 1e-3).max(1e-4);
    let tol_m = 0.75 * pd_m;

    let mut candidates: Vec<(u32, f32, f32)> = Vec::new();
    for (vid, &p) in mesh.uv.iter().enumerate() {
        let mut best_d = f32::INFINITY;
        let mut best_s = 0.0_f32;
        for seg_idx in 0..pts.len() - 1 {
            let a = pts[seg_idx];
            let b = pts[seg_idx + 1];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let l2 = dx * dx + dy * dy;
            let alpha = if l2 > 1e-12 {
                (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj_x = a[0] + alpha * dx;
            let proj_y = a[1] + alpha * dy;
            let d = (p[0] - proj_x).hypot(p[1] - proj_y);
            if d < best_d {
                best_d = d;
                best_s = cum_len[seg_idx] + alpha * l2.sqrt();
            }
        }
        if best_d <= tol_m {
            candidates.push((vid as u32, (best_s / total_len).clamp(0.0, 1.0), best_d));
        }
    }

    candidates.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Deduplicate perpendicular off-line zig-zags while preserving all conformal on-line vertices
    let min_du_m = 0.35 * pd_m;
    let mut kept: Vec<(u32, f32, f32)> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if let Some(last) = kept.last_mut() {
            if last.0 == cand.0 {
                continue;
            }
            let ds_m = (cand.1 - last.1).abs() * total_len;
            let both_conformal = last.2 < 1e-4 && cand.2 < 1e-4;
            if ds_m < min_du_m && !both_conformal {
                if cand.2 < last.2 {
                    *last = cand;
                }
                continue;
            }
        }
        kept.push(cand);
    }

    kept.into_iter().map(|(v, _, _)| v).collect()
}

fn resolve_local_verts_for_edge(
    seam_id: &str,
    er: &EdgeRef,
    mesh: &PanelMesh,
    panels: Option<&HashMap<String, PanelSpecV2>>,
) -> Result<Vec<u32>, SeamError> {
    let try_internal_from_spec = || -> Option<Vec<u32>> {
        let spec = panels?.get(&er.panel)?;
        let il = spec.internal_lines.iter().find(|l| l.id == er.edge)?;
        let verts = resolve_internal_line_vertices(mesh, il, spec.particle_distance_mm);
        if verts.len() >= 2 { Some(verts) } else { None }
    };

    match er.target {
        EdgeTargetKind::InternalLine => {
            if let Some(v) = mesh.internal_line_verts.get(&er.edge)
                && v.len() >= 2
            {
                return Ok(v.clone());
            }
            if let Some(v) = try_internal_from_spec() {
                return Ok(v);
            }
            Err(SeamError::UnknownEdge {
                seam: seam_id.into(),
                panel: er.panel.clone(),
                edge: er.edge.clone(),
            })
        }
        EdgeTargetKind::BoundaryEdge => {
            if let Some(v) = mesh.named_edge_verts.get(&er.edge) {
                return Ok(v.clone());
            }
            if let Some(v) = mesh.internal_line_verts.get(&er.edge)
                && v.len() >= 2
            {
                return Ok(v.clone());
            }
            if let Some(v) = try_internal_from_spec() {
                return Ok(v);
            }
            Err(SeamError::UnknownEdge {
                seam: seam_id.into(),
                panel: er.panel.clone(),
                edge: er.edge.clone(),
            })
        }
    }
}

fn extract_chain_with_arclen(
    seam_id: &str,
    refs: &[EdgeRef],
    offsets: &GarmentPanelOffsets,
    panels: Option<&HashMap<String, PanelSpecV2>>,
) -> Result<Vec<(u32, f32, [f32; 3])>, SeamError> {
    let mut chain: Vec<(u32, f32, [f32; 3])> = Vec::new();
    let mut total_s = 0.0_f32;

    for er in refs {
        let mesh = offsets
            .panel_meshes
            .get(&er.panel)
            .ok_or_else(|| SeamError::UnknownPanel {
                seam: seam_id.into(),
                panel: er.panel.clone(),
            })?;
        let base_off = offsets.panel_vertex_offsets[&er.panel];
        let local_verts = resolve_local_verts_for_edge(seam_id, er, mesh, panels)?;
        if local_verts.len() < 2 {
            return Err(SeamError::DegenerateEdgeChain {
                seam: seam_id.into(),
            });
        }
        // Compute normalized arc-length along this edge
        let mut s_vals = vec![0.0_f32; local_verts.len()];
        for i in 1..local_verts.len() {
            let a = mesh.uv[local_verts[i - 1] as usize];
            let b = mesh.uv[local_verts[i] as usize];
            let d = ((b[0] - a[0]).hypot(b[1] - a[1])).max(1e-8);
            s_vals[i] = s_vals[i - 1] + d;
        }
        let edge_len = s_vals.last().copied().unwrap_or(1.0).max(1e-8);

        let mut seg_pts: Vec<(u32, [f32; 2], [f32; 3])> = Vec::new();
        for (i, &lv) in local_verts.iter().enumerate() {
            let u = s_vals[i] / edge_len;
            if u + 1e-5 >= er.t0 && u - 1e-5 <= er.t1 {
                seg_pts.push((base_off + lv, mesh.uv[lv as usize], mesh.pos_3d[lv as usize]));
            }
        }
        if seg_pts.len() < 2 {
            // Ensure endpoints are included
            let i0 = ((er.t0 * (local_verts.len() - 1) as f32).floor() as usize)
                .min(local_verts.len() - 2);
            let i1 = ((er.t1 * (local_verts.len() - 1) as f32).ceil() as usize)
                .min(local_verts.len() - 1)
                .max(i0 + 1);
            seg_pts.clear();
            for &lv in &local_verts[i0..=i1] {
                seg_pts.push((base_off + lv, mesh.uv[lv as usize], mesh.pos_3d[lv as usize]));
            }
        }
        for (idx, &(gv, uv, p3)) in seg_pts.iter().enumerate() {
            if idx > 0 {
                let prev_uv = seg_pts[idx - 1].1;
                total_s += (uv[0] - prev_uv[0]).hypot(uv[1] - prev_uv[1]);
            }
            if chain.last().map(|x| x.0) != Some(gv) {
                chain.push((gv, total_s, p3));
            }
        }
    }
    if chain.len() < 2 {
        return Err(SeamError::DegenerateEdgeChain {
            seam: seam_id.into(),
        });
    }
    let norm = chain.last().unwrap().1.max(1e-8);
    for entry in &mut chain {
        entry.1 /= norm;
    }
    Ok(chain)
}

/// Map normalized parameter `u_m in [0, 1]` to `u_n in [0, 1]` via piecewise-linear notch anchors.
fn map_via_anchors(u_m: f32, anchors: &[[f32; 2]]) -> f32 {
    let mut prev_m = 0.0_f32;
    let mut prev_n = 0.0_f32;
    for &[am, an] in anchors {
        if u_m <= am {
            let t = ((u_m - prev_m) / (am - prev_m).max(1e-8)).clamp(0.0, 1.0);
            return prev_n + t * (an - prev_n);
        }
        prev_m = am;
        prev_n = an;
    }
    let t = ((u_m - prev_m) / (1.0 - prev_m).max(1e-8)).clamp(0.0, 1.0);
    prev_n + t * (1.0 - prev_n)
}

fn nearest_vertex_at_u(chain: &[(u32, f32, [f32; 3])], u_target: f32) -> u32 {
    chain
        .iter()
        .min_by(|a, b| {
            (a.1 - u_target)
                .abs()
                .partial_cmp(&(b.1 - u_target).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|x| x.0)
        .unwrap_or(chain[0].0)
}

/// Compile M:N seams, notch anchors, Seam Taping, Turned/Custom folds, and Elastic bands.
pub fn compile_seams_and_elastics(
    seams: &[SeamSpecV2],
    elastics: &[ElasticSpec],
    offsets: &GarmentPanelOffsets,
) -> Result<CompiledSeams, SeamError> {
    compile_seams_inner(seams, elastics, &[], offsets, None)
}

/// Full compiler for M:N seams, Elastic bands, and P2 physical trims
/// (`Zipper`, `Piping`, `Puckering`, `ButtonPair`).
pub fn compile_seams_elastics_and_trims(
    seams: &[SeamSpecV2],
    elastics: &[ElasticSpec],
    trims: &[TrimSpec],
    offsets: &GarmentPanelOffsets,
) -> Result<CompiledSeams, SeamError> {
    compile_seams_inner(seams, elastics, trims, offsets, None)
}

/// Full compiler accepting `PanelSpecV2` metadata so `EdgeTargetKind::InternalLine` references
/// can also be resolved directly from `PanelMesh.uv` against `PanelSpecV2.internal_lines` even
/// when `PanelMesh.internal_line_verts` is unpopulated.
pub fn compile_seams_with_specs(
    seams: &[SeamSpecV2],
    elastics: &[ElasticSpec],
    trims: &[TrimSpec],
    offsets: &GarmentPanelOffsets,
    panels: &HashMap<String, PanelSpecV2>,
) -> Result<CompiledSeams, SeamError> {
    compile_seams_inner(seams, elastics, trims, offsets, Some(panels))
}

fn compile_seams_inner(
    seams: &[SeamSpecV2],
    elastics: &[ElasticSpec],
    trims: &[TrimSpec],
    offsets: &GarmentPanelOffsets,
    panels: Option<&HashMap<String, PanelSpecV2>>,
) -> Result<CompiledSeams, SeamError> {
    let mut out = CompiledSeams::default();

    for seam in seams {
        seam.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;

        // Respect MD Deactivate Pattern + Deactivate Sewing flag
        if let Some(panel_map) = panels {
            let skip = seam
                .side_m
                .iter()
                .chain(&seam.side_n)
                .any(|er| {
                    panel_map
                        .get(&er.panel)
                        .is_some_and(|p| p.deactivated && p.deactivate_sewing)
                });
            if skip {
                continue;
            }
        }

        let chain_m = extract_chain_with_arclen(&seam.id, &seam.side_m, offsets, panels)?;
        let mut chain_n = extract_chain_with_arclen(&seam.id, &seam.side_n, offsets, panels)?;

        // Explicit reverse control (eliminates fragile 2D slope heuristic; Auto uses 3D proximity vote)
        let do_reverse = match seam.reverse {
            ReverseMode::Forward => false,
            ReverseMode::Reversed => true,
            ReverseMode::Auto => {
                let d_fwd = dist3(chain_m[0].2, chain_n[0].2)
                    + dist3(chain_m.last().unwrap().2, chain_n.last().unwrap().2);
                let d_rev = dist3(chain_m[0].2, chain_n.last().unwrap().2)
                    + dist3(chain_m.last().unwrap().2, chain_n[0].2);
                d_rev < d_fwd
            }
        };
        if do_reverse {
            chain_n.reverse();
            for entry in &mut chain_n {
                entry.1 = 1.0 - entry.1;
            }
        }

        let sublayer_bias = match seam.sublayer {
            SublayerOrder::Auto => 0,
            SublayerOrder::Front => 1,
            SublayerOrder::Back => -1,
        };
        let tension_ratio = seam.tension.as_ref().map(|t| t.ratio).unwrap_or(1.0);
        let is_taped = u32::from(seam.tape.is_some());
        let weld_ready = u32::from(seam.weld);

        // Emit stitch constraints from every M vertex to its anchor-mapped N vertex
        let mut seen_pairs: HashSet<(u32, u32)> = HashSet::new();
        for &(vm, um, _) in &chain_m {
            let un = map_via_anchors(um, &seam.anchors);
            let vn = nearest_vertex_at_u(&chain_n, un);
            if vm == vn {
                continue;
            }
            let key = if vm < vn { (vm, vn) } else { (vn, vm) };
            if seen_pairs.insert(key) {
                out.seam_constraints.push(SeamConstraintPod {
                    v_a: vm,
                    v_b: vn,
                    rest_len: 0.0,
                    compliance: seam.compliance,
                    tension_ratio,
                    sublayer_bias,
                    is_elastic: 0,
                    is_taped,
                    weld_ready,
                    _pad: [0; 3],
                });
                if seam.weld {
                    out.weld_pairs.push((vm, vn));
                }
            }
        }

        // Seam Taping: high-stiffness inextensible edge constraints along both sewn boundaries
        if let Some(tape) = &seam.tape {
            let tape_comp = (1.0 / tape.stiffness.max(100.0)).min(1e-5);
            for chain in [&chain_m, &chain_n] {
                for w in chain.windows(2) {
                    let rest = dist3(w[0].2, w[1].2);
                    out.seam_constraints.push(SeamConstraintPod {
                        v_a: w[0].0,
                        v_b: w[1].0,
                        rest_len: rest,
                        compliance: tape_comp,
                        tension_ratio: 1.0,
                        sublayer_bias: 0,
                        is_elastic: 0,
                        is_taped: 1,
                        weld_ready: 0,
                        _pad: [0; 3],
                    });
                }
            }
        }

        // Seam fold metadata (signed_dihedral_angle == 0.0 rad is 180° flat coplanar):
        // - MD `seam_line_type == SeamLineType::Turned` = 180° flat-pressed seam (Press tool) with boosted fold stiffness
        // - `SeamLineType::Flat` = 180° flat coplanar (`rest_angle = 0.0`)
        // - `SeamLineType::Custom` maps `(180.0 - fold_angle_deg).to_radians()` for Custom, `0.0` for Flat, `PI` for Turned lining
        let (target_angle_rad, eff_fold_strength) = match seam.seam_line_type {
            SeamLineType::Turned => (0.0_f32, seam.fold_strength.max(80.0)),
            SeamLineType::Flat => (0.0_f32, seam.fold_strength),
            SeamLineType::Custom => {
                let ang = match seam.seam_type {
                    SeamType::Flat => 0.0_f32,
                    SeamType::Turned => std::f32::consts::PI,
                    SeamType::Custom => (180.0 - seam.fold_angle_deg).to_radians(),
                };
                (ang, seam.fold_strength)
            }
        };
        if eff_fold_strength > 0.0 && chain_m.len() >= 2 && chain_n.len() >= 2 {
            // Map boundary edge (u, v) to an interior opposite vertex on each side so the hinge
            // triangles remain non-degenerate even once the sewn edges pull together.
            let mut opp_map_m: HashMap<(u32, u32), u32> = HashMap::new();
            let mut opp_map_n: HashMap<(u32, u32), u32> = HashMap::new();
            for er in &seam.side_m {
                if let (Some(mesh), Some(&voff)) = (
                    offsets.panel_meshes.get(&er.panel),
                    offsets.panel_vertex_offsets.get(&er.panel),
                ) {
                    for &[a, b, c] in &mesh.triangles {
                        let (ga, gb, gc) = (voff + a, voff + b, voff + c);
                        for (e0, e1, opp) in [(ga, gb, gc), (gb, gc, ga), (gc, ga, gb)] {
                            let k = if e0 < e1 { (e0, e1) } else { (e1, e0) };
                            opp_map_m.entry(k).or_insert(opp);
                        }
                    }
                }
            }
            for er in &seam.side_n {
                if let (Some(mesh), Some(&voff)) = (
                    offsets.panel_meshes.get(&er.panel),
                    offsets.panel_vertex_offsets.get(&er.panel),
                ) {
                    for &[a, b, c] in &mesh.triangles {
                        let (ga, gb, gc) = (voff + a, voff + b, voff + c);
                        for (e0, e1, opp) in [(ga, gb, gc), (gb, gc, ga), (gc, ga, gb)] {
                            let k = if e0 < e1 { (e0, e1) } else { (e1, e0) };
                            opp_map_n.entry(k).or_insert(opp);
                        }
                    }
                }
            }

            let stiff_boost = if seam.seam_line_type == SeamLineType::Turned {
                0.50
            } else {
                0.15
            };
            for w in chain_m.windows(2) {
                let vn0 = nearest_vertex_at_u(&chain_n, map_via_anchors(w[0].1, &seam.anchors));
                let vn1 = nearest_vertex_at_u(&chain_n, map_via_anchors(w[1].1, &seam.anchors));
                let km = if w[0].0 < w[1].0 {
                    (w[0].0, w[1].0)
                } else {
                    (w[1].0, w[0].0)
                };
                let kn = if vn0 < vn1 { (vn0, vn1) } else { (vn1, vn0) };
                let opp_m = opp_map_m.get(&km).copied().unwrap_or(vn0);
                let opp_n = opp_map_n.get(&kn).copied().unwrap_or(vn1);
                let v0 = w[0].0;
                let v1 = w[1].0;
                if v0 != v1
                    && opp_m != opp_n
                    && v0 != opp_m
                    && v0 != opp_n
                    && v1 != opp_m
                    && v1 != opp_n
                {
                    out.seam_fold_bends.push(BendConstraintPod {
                        v: [v0, v1, opp_m, opp_n],
                        rest_angle: target_angle_rad,
                        bend_stiff: stiff_boost * (eff_fold_strength / 100.0),
                        buckling_angle_rad: std::f32::consts::PI,
                        buckling_stiffness: 1.0,
                        plastic_thresh_rad: std::f32::consts::PI,
                        plastic_rate: 0.0,
                        plastic_hardening: 0.0,
                        is_seam_fold: 1,
                        fold_strength: eff_fold_strength,
                        rest_edge_len: dist3(w[0].2, w[1].2).max(1e-4),
                        _pad: [0.0; 2],
                    });
                }
            }
        }
    }

    // Compile Elastic contraction constraints along boundary edges or internal lines
    for el in elastics {
        el.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;
        let er = EdgeRef {
            panel: el.panel.clone(),
            edge: el.edge_or_line.clone(),
            t0: el.t0,
            t1: el.t1,
            ..Default::default()
        };
        let chain = extract_chain_with_arclen(&el.id, &[er], offsets, panels)?;
        let mesh = &offsets.panel_meshes[&el.panel];
        let base_off = offsets.panel_vertex_offsets[&el.panel];
        let comp = 1.0 / (el.strength * 500.0).max(1.0);
        for w in chain.windows(2) {
            let la = (w[0].0 - base_off) as usize;
            let lb = (w[1].0 - base_off) as usize;
            let uva = mesh.uv[la];
            let uvb = mesh.uv[lb];
            let rest_len = (uvb[0] - uva[0]).hypot(uvb[1] - uva[1]) * el.ratio;
            out.seam_constraints.push(SeamConstraintPod {
                v_a: w[0].0,
                v_b: w[1].0,
                rest_len,
                compliance: comp,
                tension_ratio: el.ratio,
                sublayer_bias: 0,
                is_elastic: 1,
                is_taped: 0,
                weld_ready: 0,
                _pad: [0; 3],
            });
        }
    }

    // Compile P2 Physical Trims (Zipper, Piping, Puckering, ButtonPair)
    for trim in trims {
        trim.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;
        match trim {
            TrimSpec::Zipper {
                id,
                side_m,
                side_n,
                reverse,
                pull_progress,
                teeth_stiffness,
                closed_offset_mm,
                ..
            } => {
                let chain_m = extract_chain_with_arclen(id, side_m, offsets, panels)?;
                let mut chain_n = extract_chain_with_arclen(id, side_n, offsets, panels)?;
                let do_rev = match reverse {
                    ReverseMode::Forward => false,
                    ReverseMode::Reversed => true,
                    ReverseMode::Auto => {
                        let d_fwd = dist3(chain_m[0].2, chain_n[0].2)
                            + dist3(chain_m.last().unwrap().2, chain_n.last().unwrap().2);
                        let d_rev = dist3(chain_m[0].2, chain_n.last().unwrap().2)
                            + dist3(chain_m.last().unwrap().2, chain_n[0].2);
                        d_rev < d_fwd
                    }
                };
                if do_rev {
                    chain_n.reverse();
                    for entry in &mut chain_n {
                        entry.1 = 1.0 - entry.1;
                    }
                }
                let teeth_comp = (1.0 / teeth_stiffness.max(100.0)).min(1e-5);
                let gap_m = (*closed_offset_mm * 1e-3).max(0.0);
                // Only stitch teeth along zipped fraction u <= pull_progress
                for &(vm, um, _) in &chain_m {
                    if um <= *pull_progress + 1e-4 {
                        let vn = nearest_vertex_at_u(&chain_n, um);
                        if vm != vn {
                            out.seam_constraints.push(SeamConstraintPod {
                                v_a: vm,
                                v_b: vn,
                                rest_len: gap_m,
                                compliance: teeth_comp,
                                tension_ratio: 1.0,
                                sublayer_bias: 0,
                                is_elastic: 0,
                                is_taped: 0,
                                weld_ready: 0, // zippers remain unzippable, never permanently welded
                                _pad: [0; 3],
                            });
                        }
                    }
                }
                // Stiff zipper tape along both full edges
                for chain in [&chain_m, &chain_n] {
                    for w in chain.windows(2) {
                        let seg_len = dist3(w[0].2, w[1].2);
                        out.seam_constraints.push(SeamConstraintPod {
                            v_a: w[0].0,
                            v_b: w[1].0,
                            rest_len: seg_len,
                            compliance: teeth_comp,
                            tension_ratio: 1.0,
                            sublayer_bias: 0,
                            is_elastic: 0,
                            is_taped: 1,
                            weld_ready: 0,
                            _pad: [0; 3],
                        });
                        out.extra_vertex_mass_kg.push((w[0].0, 0.008 * seg_len));
                    }
                }
            }
            TrimSpec::Piping {
                id,
                panel,
                edge_or_line,
                t0,
                t1,
                radius_mm,
                bend_stiffness,
                density_g_per_m,
            } => {
                let er = EdgeRef {
                    panel: panel.clone(),
                    edge: edge_or_line.clone(),
                    t0: *t0,
                    t1: *t1,
                    ..Default::default()
                };
                let chain = extract_chain_with_arclen(id, &[er], offsets, panels)?;
                let rad_m = *radius_mm * 1e-3;
                let kg_per_m = *density_g_per_m * 1e-3;
                for w in chain.windows(2) {
                    let seg_len = dist3(w[0].2, w[1].2).max(1e-4);
                    out.piping_radius_overrides.push((w[0].0, rad_m));
                    out.piping_radius_overrides.push((w[1].0, rad_m));
                    out.extra_vertex_mass_kg.push((w[0].0, 0.5 * kg_per_m * seg_len));
                    out.extra_vertex_mass_kg.push((w[1].0, 0.5 * kg_per_m * seg_len));
                    // Rod-like inelastic cord tension along piping
                    out.seam_constraints.push(SeamConstraintPod {
                        v_a: w[0].0,
                        v_b: w[1].0,
                        rest_len: seg_len,
                        compliance: 1e-6,
                        tension_ratio: 1.0,
                        sublayer_bias: 0,
                        is_elastic: 0,
                        is_taped: 1,
                        weld_ready: 0,
                        _pad: [0; 3],
                    });
                }
                // Stiff rod bending across consecutive triples along the piped cord
                for w in chain.windows(3) {
                    let chord = dist3(w[0].2, w[2].2).max(1e-4);
                    let comp = (1.0 / (bend_stiffness * 2000.0).max(10.0)).min(1e-3);
                    out.seam_constraints.push(SeamConstraintPod {
                        v_a: w[0].0,
                        v_b: w[2].0,
                        rest_len: chord,
                        compliance: comp,
                        tension_ratio: 1.0,
                        sublayer_bias: 0,
                        is_elastic: 1,
                        is_taped: 0,
                        weld_ready: 0,
                        _pad: [0; 3],
                    });
                }
            }
            TrimSpec::Puckering {
                id,
                panel,
                edge_or_line,
                t0,
                t1,
                shrinkage_ratio,
                ..
            } => {
                let er = EdgeRef {
                    panel: panel.clone(),
                    edge: edge_or_line.clone(),
                    t0: *t0,
                    t1: *t1,
                    ..Default::default()
                };
                let chain = extract_chain_with_arclen(id, &[er], offsets, panels)?;
                let mesh = &offsets.panel_meshes[panel];
                let base_off = offsets.panel_vertex_offsets[panel];
                for (seg_i, w) in chain.windows(2).enumerate() {
                    let la = (w[0].0 - base_off) as usize;
                    let lb = (w[1].0 - base_off) as usize;
                    let d_uv = (mesh.uv[lb][0] - mesh.uv[la][0]).hypot(mesh.uv[lb][1] - mesh.uv[la][1]);
                    // Subtle alternating modulation creates micro-pucker wave along the seam
                    let alt = if seg_i % 2 == 0 { 0.98 } else { 1.02 };
                    let target = d_uv * (*shrinkage_ratio * alt).clamp(0.65, 1.0);
                    out.seam_constraints.push(SeamConstraintPod {
                        v_a: w[0].0,
                        v_b: w[1].0,
                        rest_len: target,
                        compliance: 2e-4,
                        tension_ratio: *shrinkage_ratio,
                        sublayer_bias: 0,
                        is_elastic: 1,
                        is_taped: 0,
                        weld_ready: 0,
                        _pad: [0; 3],
                    });
                }
            }
            TrimSpec::ButtonPair {
                id,
                button_panel,
                button_uv,
                hole_panel,
                hole_uv,
                radius_mm,
                stiffness,
                engaged,
            } => {
                let nearest_global = |panel_name: &str, target_uv: [f32; 2]| -> Result<u32, SeamError> {
                    let mesh = offsets
                        .panel_meshes
                        .get(panel_name)
                        .ok_or_else(|| SeamError::UnknownPanel {
                            seam: id.clone(),
                            panel: panel_name.into(),
                        })?;
                    let off = offsets.panel_vertex_offsets[panel_name];
                    let best = mesh
                        .uv
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let da = (a[0] - target_uv[0]).hypot(a[1] - target_uv[1]);
                            let db = (b[0] - target_uv[0]).hypot(b[1] - target_uv[1]);
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(i, _)| off + i as u32)
                        .ok_or_else(|| SeamError::DegenerateEdgeChain { seam: id.clone() })?;
                    Ok(best)
                };
                let vb = nearest_global(button_panel, *button_uv)?;
                let vh = nearest_global(hole_panel, *hole_uv)?;
                let comp = (1.0 / stiffness.max(100.0)).min(1e-4);
                out.button_constraints.push(ButtonConstraintPod {
                    v_button: vb,
                    v_hole: vh,
                    radius_m: *radius_mm * 1e-3,
                    compliance: comp,
                    engaged: u32::from(*engaged),
                    _pad: [0; 3],
                });
                if *engaged && vb != vh {
                    out.seam_constraints.push(SeamConstraintPod {
                        v_a: vb,
                        v_b: vh,
                        rest_len: (*radius_mm * 0.25e-3).max(0.001),
                        compliance: comp,
                        tension_ratio: 1.0,
                        sublayer_bias: 1,
                        is_elastic: 0,
                        is_taped: 0,
                        weld_ready: 0,
                        _pad: [0; 3],
                    });
                }
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Automatic Seam / Elastic / Trim Topology Remapping
// ============================================================================

enum EdgeRemapOutcome {
    Unchanged(EdgeRef),
    Remapped {
        fragments: Vec<EdgeRef>,
        flipped: bool,
        split: bool,
    },
    Removed,
}

fn flip_reverse_mode(mode: ReverseMode) -> ReverseMode {
    match mode {
        ReverseMode::Forward => ReverseMode::Reversed,
        ReverseMode::Reversed => ReverseMode::Forward,
        ReverseMode::Auto => ReverseMode::Auto,
    }
}

fn remap_single_edge_ref(
    er: &EdgeRef,
    remap_map: &HashMap<(&str, &str), Vec<&EdgeRemapEntry>>,
    removed_set: &HashSet<(&str, &str)>,
) -> EdgeRemapOutcome {
    let key = (er.panel.as_str(), er.edge.as_str());
    if let Some(entries) = remap_map.get(&key) {
        let mut frags: Vec<EdgeRef> = Vec::new();
        let mut any_reversed = false;
        for entry in entries {
            let ov0 = er.t0.max(entry.old_t0);
            let ov1 = er.t1.min(entry.old_t1);
            if ov1 - ov0 <= 1e-6 {
                continue;
            }
            let old_span = (entry.old_t1 - entry.old_t0).max(1e-8);
            let f0 = ((ov0 - entry.old_t0) / old_span).clamp(0.0, 1.0);
            let f1 = ((ov1 - entry.old_t0) / old_span).clamp(0.0, 1.0);
            let new_span = entry.new_t1 - entry.new_t0;
            let (mapped_t0, mapped_t1) = if !entry.reversed {
                (entry.new_t0 + f0 * new_span, entry.new_t0 + f1 * new_span)
            } else {
                any_reversed = true;
                (entry.new_t1 - f1 * new_span, entry.new_t1 - f0 * new_span)
            };
            let t0 = mapped_t0.clamp(0.0, 1.0);
            let t1 = mapped_t1.clamp(0.0, 1.0);
            if t1 - t0 > 1e-6 {
                frags.push(EdgeRef {
                    panel: entry.new_panel.clone(),
                    edge: entry.new_edge.clone(),
                    t0,
                    t1,
                    target: er.target,
                });
            }
        }
        if frags.is_empty() {
            return EdgeRemapOutcome::Removed;
        }
        let split = frags.len() > 1;
        return EdgeRemapOutcome::Remapped {
            fragments: frags,
            flipped: any_reversed,
            split,
        };
    }

    if removed_set.contains(&key) {
        return EdgeRemapOutcome::Removed;
    }

    EdgeRemapOutcome::Unchanged(er.clone())
}

struct ChainRemapResult {
    refs: Vec<EdgeRef>,
    changed: bool,
    split: bool,
    flipped: bool,
    dropped_edges: Vec<String>,
}

fn remap_edge_chain(
    chain: &[EdgeRef],
    remap_map: &HashMap<(&str, &str), Vec<&EdgeRemapEntry>>,
    removed_set: &HashSet<(&str, &str)>,
) -> ChainRemapResult {
    let mut new_refs = Vec::with_capacity(chain.len());
    let mut changed = false;
    let mut split = false;
    let mut flipped = false;
    let mut dropped_edges = Vec::new();

    for er in chain {
        match remap_single_edge_ref(er, remap_map, removed_set) {
            EdgeRemapOutcome::Unchanged(orig) => new_refs.push(orig),
            EdgeRemapOutcome::Remapped {
                fragments,
                flipped: f,
                split: s,
            } => {
                changed = true;
                split |= s;
                flipped ^= f;
                new_refs.extend(fragments);
            }
            EdgeRemapOutcome::Removed => {
                changed = true;
                dropped_edges.push(format!("{}.{}", er.panel, er.edge));
            }
        }
    }

    ChainRemapResult {
        refs: new_refs,
        changed,
        split,
        flipped,
        dropped_edges,
    }
}

/// Automatically remap all `EdgeRef`s in `SeamSpecV2`, `ElasticSpec`, and `TrimSpec`
/// (`Zipper`, `Piping`, `Puckering`) according to a `TopologyRemapReport` emitted by
/// structural 2D pattern editing operations (e.g., `cut_panel_by_line`, `merge`, `unfold`, `dart`).
pub fn remap_topology_after_edit(
    seams: &mut Vec<SeamSpecV2>,
    elastics: &mut Vec<ElasticSpec>,
    trims: &mut Vec<TrimSpec>,
    report: &TopologyRemapReport,
) -> SeamRemapStats {
    let mut stats = SeamRemapStats::default();

    let removed_set: HashSet<(&str, &str)> = report
        .removed_edges
        .iter()
        .map(|(p, e)| (p.as_str(), e.as_str()))
        .collect();

    let mut remap_map: HashMap<(&str, &str), Vec<&EdgeRemapEntry>> = HashMap::new();
    for entry in &report.remapped_edges {
        remap_map
            .entry((entry.old_panel.as_str(), entry.old_edge.as_str()))
            .or_default()
            .push(entry);
    }
    for bucket in remap_map.values_mut() {
        bucket.sort_by(|a, b| {
            a.old_t0
                .partial_cmp(&b.old_t0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.old_t1
                        .partial_cmp(&b.old_t1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
    }

    // 1. Remap SeamSpecV2 entries
    let mut next_seams = Vec::with_capacity(seams.len());
    for mut seam in seams.drain(..) {
        let rm = remap_edge_chain(&seam.side_m, &remap_map, &removed_set);
        let rn = remap_edge_chain(&seam.side_n, &remap_map, &removed_set);

        if rm.refs.is_empty() || rn.refs.is_empty() {
            stats.seams_removed += 1;
            let mut dropped = rm.dropped_edges;
            dropped.extend(rn.dropped_edges);
            stats.warnings.push(format!(
                "removed seam '{}' after '{}': edge(s) [{}] no longer exist",
                seam.id,
                report.op,
                dropped.join(", ")
            ));
            continue;
        }

        if rm.changed || rn.changed {
            for d in rm.dropped_edges.iter().chain(rn.dropped_edges.iter()) {
                stats.warnings.push(format!(
                    "seam '{}' dropped removed edge '{}' after '{}'",
                    seam.id, d, report.op
                ));
            }
            seam.side_m = rm.refs;
            seam.side_n = rn.refs;
            if rm.flipped ^ rn.flipped {
                seam.reverse = flip_reverse_mode(seam.reverse);
            }
            if rm.flipped && !seam.anchors.is_empty() {
                seam.anchors.reverse();
                for a in &mut seam.anchors {
                    a[0] = (1.0 - a[0]).clamp(1e-4, 1.0 - 1e-4);
                    a[1] = (1.0 - a[1]).clamp(1e-4, 1.0 - 1e-4);
                }
            }
            stats.seams_updated += 1;
            if rm.split || rn.split {
                stats.seams_split += 1;
            }
        }
        next_seams.push(seam);
    }
    *seams = next_seams;

    // 2. Remap ElasticSpec entries
    let mut next_elastics = Vec::with_capacity(elastics.len());
    for el in elastics.drain(..) {
        let er = EdgeRef {
            panel: el.panel.clone(),
            edge: el.edge_or_line.clone(),
            t0: el.t0,
            t1: el.t1,
            target: EdgeTargetKind::BoundaryEdge,
        };
        match remap_single_edge_ref(&er, &remap_map, &removed_set) {
            EdgeRemapOutcome::Unchanged(_) => next_elastics.push(el),
            EdgeRemapOutcome::Removed => {
                stats.warnings.push(format!(
                    "removed elastic '{}' after '{}': edge '{}.{}' was removed",
                    el.id, report.op, el.panel, el.edge_or_line
                ));
            }
            EdgeRemapOutcome::Remapped { fragments, .. } => {
                stats.elastics_updated += 1;
                if fragments.len() == 1 {
                    let f = &fragments[0];
                    let mut updated = el;
                    updated.panel = f.panel.clone();
                    updated.edge_or_line = f.edge.clone();
                    updated.t0 = f.t0;
                    updated.t1 = f.t1;
                    next_elastics.push(updated);
                } else {
                    for (idx, f) in fragments.into_iter().enumerate() {
                        let mut part = el.clone();
                        part.id = format!("{}_part_{idx}", el.id);
                        part.panel = f.panel;
                        part.edge_or_line = f.edge;
                        part.t0 = f.t0;
                        part.t1 = f.t1;
                        next_elastics.push(part);
                    }
                }
            }
        }
    }
    *elastics = next_elastics;

    // 3. Remap TrimSpec entries (Zipper, Piping, Puckering; ButtonPair preserved)
    let mut next_trims = Vec::with_capacity(trims.len());
    for trim in trims.drain(..) {
        match trim {
            TrimSpec::Zipper {
                id,
                side_m,
                side_n,
                mut reverse,
                pull_progress,
                teeth_stiffness,
                tape_width_mm,
                closed_offset_mm,
            } => {
                let rm = remap_edge_chain(&side_m, &remap_map, &removed_set);
                let rn = remap_edge_chain(&side_n, &remap_map, &removed_set);
                if rm.refs.is_empty() || rn.refs.is_empty() {
                    stats.warnings.push(format!(
                        "removed zipper trim '{}' after '{}': referenced edge(s) removed",
                        id, report.op
                    ));
                    continue;
                }
                if rm.changed || rn.changed {
                    if rm.flipped ^ rn.flipped {
                        reverse = flip_reverse_mode(reverse);
                    }
                    stats.trims_updated += 1;
                }
                next_trims.push(TrimSpec::Zipper {
                    id,
                    side_m: rm.refs,
                    side_n: rn.refs,
                    reverse,
                    pull_progress,
                    teeth_stiffness,
                    tape_width_mm,
                    closed_offset_mm,
                });
            }
            TrimSpec::Piping {
                id,
                panel,
                edge_or_line,
                t0,
                t1,
                radius_mm,
                bend_stiffness,
                density_g_per_m,
            } => {
                let er = EdgeRef {
                    panel: panel.clone(),
                    edge: edge_or_line.clone(),
                    t0,
                    t1,
                    target: EdgeTargetKind::BoundaryEdge,
                };
                match remap_single_edge_ref(&er, &remap_map, &removed_set) {
                    EdgeRemapOutcome::Unchanged(_) => next_trims.push(TrimSpec::Piping {
                        id,
                        panel,
                        edge_or_line,
                        t0,
                        t1,
                        radius_mm,
                        bend_stiffness,
                        density_g_per_m,
                    }),
                    EdgeRemapOutcome::Removed => {
                        stats.warnings.push(format!(
                            "removed piping trim '{}' after '{}': edge '{}.{}' was removed",
                            id, report.op, panel, edge_or_line
                        ));
                    }
                    EdgeRemapOutcome::Remapped { fragments, .. } => {
                        stats.trims_updated += 1;
                        let single = fragments.len() == 1;
                        for (idx, f) in fragments.into_iter().enumerate() {
                            next_trims.push(TrimSpec::Piping {
                                id: if single {
                                    id.clone()
                                } else {
                                    format!("{id}_part_{idx}")
                                },
                                panel: f.panel,
                                edge_or_line: f.edge,
                                t0: f.t0,
                                t1: f.t1,
                                radius_mm,
                                bend_stiffness,
                                density_g_per_m,
                            });
                        }
                    }
                }
            }
            TrimSpec::Puckering {
                id,
                panel,
                edge_or_line,
                t0,
                t1,
                amplitude_mm,
                wavelength_mm,
                shrinkage_ratio,
            } => {
                let er = EdgeRef {
                    panel: panel.clone(),
                    edge: edge_or_line.clone(),
                    t0,
                    t1,
                    target: EdgeTargetKind::BoundaryEdge,
                };
                match remap_single_edge_ref(&er, &remap_map, &removed_set) {
                    EdgeRemapOutcome::Unchanged(_) => next_trims.push(TrimSpec::Puckering {
                        id,
                        panel,
                        edge_or_line,
                        t0,
                        t1,
                        amplitude_mm,
                        wavelength_mm,
                        shrinkage_ratio,
                    }),
                    EdgeRemapOutcome::Removed => {
                        stats.warnings.push(format!(
                            "removed puckering trim '{}' after '{}': edge '{}.{}' was removed",
                            id, report.op, panel, edge_or_line
                        ));
                    }
                    EdgeRemapOutcome::Remapped { fragments, .. } => {
                        stats.trims_updated += 1;
                        let single = fragments.len() == 1;
                        for (idx, f) in fragments.into_iter().enumerate() {
                            next_trims.push(TrimSpec::Puckering {
                                id: if single {
                                    id.clone()
                                } else {
                                    format!("{id}_part_{idx}")
                                },
                                panel: f.panel,
                                edge_or_line: f.edge,
                                t0: f.t0,
                                t1: f.t1,
                                amplitude_mm,
                                wavelength_mm,
                                shrinkage_ratio,
                            });
                        }
                    }
                }
            }
            other @ TrimSpec::ButtonPair { .. } => next_trims.push(other),
        }
    }
    *trims = next_trims;

    stats
}

// ============================================================================
// Notch-to-Seam Anchor Auto-Alignment
// ============================================================================

fn polyline_length_2d(pts: &[[f32; 2]]) -> f32 {
    pts.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

fn edge_ref_length_m(er: &EdgeRef, panels: &HashMap<String, PanelSpecV2>) -> f32 {
    let span = (er.t1 - er.t0).max(1e-6);
    let Some(panel) = panels.get(&er.panel) else {
        return span;
    };
    let full_len = match er.target {
        EdgeTargetKind::InternalLine => panel
            .internal_lines
            .iter()
            .find(|il| il.id == er.edge)
            .map(|il| polyline_length_2d(&il.points_2d))
            .unwrap_or(0.0),
        EdgeTargetKind::BoundaryEdge => panel
            .named_edges
            .iter()
            .find(|ne| ne.name == er.edge)
            .map(|ne| {
                let pts: Vec<[f32; 2]> = ne
                    .vertex_indices
                    .iter()
                    .filter_map(|&vi| panel.outer_loop.get(vi).copied())
                    .collect();
                polyline_length_2d(&pts)
            })
            .or_else(|| {
                panel
                    .internal_lines
                    .iter()
                    .find(|il| il.id == er.edge)
                    .map(|il| polyline_length_2d(&il.points_2d))
            })
            .unwrap_or(0.0),
    };
    if full_len > 1e-6 {
        full_len * span
    } else {
        span
    }
}

fn collect_chain_notches(
    chain: &[EdgeRef],
    panels: &HashMap<String, PanelSpecV2>,
    invert_u: bool,
) -> Vec<(f32, u8)> {
    let seg_lens: Vec<f32> = chain.iter().map(|er| edge_ref_length_m(er, panels)).collect();
    let total_len: f32 = seg_lens.iter().sum::<f32>().max(1e-8);

    let mut out: Vec<(f32, u8)> = Vec::new();
    let mut cum = 0.0_f32;
    for (er, &slen) in chain.iter().zip(seg_lens.iter()) {
        if let Some(panel) = panels.get(&er.panel) {
            let span = (er.t1 - er.t0).max(1e-8);
            // Match notch.edge directly against er.edge or a curve_edge id/name alias
            let matching_curve_ids: HashSet<&str> = panel
                .curve_edges
                .iter()
                .filter(|ce| ce.id == er.edge || ce.name == er.edge)
                .flat_map(|ce| [ce.id.as_str(), ce.name.as_str()])
                .collect();
            for notch in &panel.notches {
                let edge_matches = notch.edge == er.edge
                    || matching_curve_ids.contains(notch.edge.as_str());
                if !edge_matches {
                    continue;
                }
                if notch.u >= er.t0 - 1e-5 && notch.u <= er.t1 + 1e-5 {
                    let local_frac = ((notch.u - er.t0) / span).clamp(0.0, 1.0);
                    let mut u_chain = (cum + local_frac * slen) / total_len;
                    if invert_u {
                        u_chain = 1.0 - u_chain;
                    }
                    if u_chain > 1e-4 && u_chain < 1.0 - 1e-4 {
                        out.push((u_chain, notch.count.max(1)));
                    }
                }
            }
        }
        cum += slen;
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Optimal order-preserving nearest matching between sorted lists `a` and `b`
/// (matches all `min(a.len(), b.len())` items minimizing sum of `|a_i - b_j|`).
fn monotonic_nearest_pairs(a: &[f32], b: &[f32]) -> Vec<[f32; 2]> {
    let p = a.len();
    let q = b.len();
    if p == 0 || q == 0 {
        return Vec::new();
    }
    if p == q {
        return (0..p).map(|i| [a[i], b[i]]).collect();
    }
    if p > q {
        return monotonic_nearest_pairs(b, a)
            .into_iter()
            .map(|[ub, ua]| [ua, ub])
            .collect();
    }
    // Here p < q: match every element of `a` to a strictly increasing subsequence of `b`
    let mut dp = vec![vec![f32::INFINITY; q + 1]; p + 1];
    let mut take = vec![vec![false; q + 1]; p + 1];
    dp[0].fill(0.0);
    for i in 1..=p {
        for j in i..=q {
            let skip = dp[i][j - 1];
            let match_cost = dp[i - 1][j - 1] + (a[i - 1] - b[j - 1]).abs();
            if match_cost <= skip {
                dp[i][j] = match_cost;
                take[i][j] = true;
            } else {
                dp[i][j] = skip;
            }
        }
    }
    let mut pairs = Vec::with_capacity(p);
    let mut i = p;
    let mut j = q;
    while i > 0 && j > 0 {
        if take[i][j] {
            pairs.push([a[i - 1], b[j - 1]]);
            i -= 1;
            j -= 1;
        } else {
            j -= 1;
        }
    }
    pairs.reverse();
    pairs
}

/// Pair matching `NotchSpec` positions along `seam.side_m` and `seam.side_n` (matching by notch
/// `count` and nearest normalized order) into strictly increasing `seam.anchors` in `(0, 1)`.
/// Returns the number of aligned anchors written to `seam.anchors`.
pub fn sync_seam_anchors_from_notches(
    seam: &mut SeamSpecV2,
    panels: &HashMap<String, PanelSpecV2>,
) -> usize {
    let invert_n = matches!(seam.reverse, ReverseMode::Reversed);
    let notches_m = collect_chain_notches(&seam.side_m, panels, false);
    let notches_n = collect_chain_notches(&seam.side_n, panels, invert_n);

    let mut groups_m: BTreeMap<u8, Vec<f32>> = BTreeMap::new();
    let mut groups_n: BTreeMap<u8, Vec<f32>> = BTreeMap::new();
    for (u, cnt) in notches_m {
        groups_m.entry(cnt).or_default().push(u);
    }
    for (u, cnt) in notches_n {
        groups_n.entry(cnt).or_default().push(u);
    }

    let mut raw_pairs: Vec<[f32; 2]> = Vec::new();
    for (cnt, ms) in &groups_m {
        if let Some(ns) = groups_n.get(cnt) {
            raw_pairs.extend(monotonic_nearest_pairs(ms, ns));
        }
    }

    raw_pairs.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });

    // Enforce strict monotonicity in both u_m and u_n within (0, 1) as required by SeamSpecV2::validate
    let mut aligned: Vec<[f32; 2]> = Vec::with_capacity(raw_pairs.len());
    let mut prev_m = 0.0_f32;
    let mut prev_n = 0.0_f32;
    for [um, un] in raw_pairs {
        if um > prev_m + 1e-4 && um < 1.0 - 1e-4 && un > prev_n + 1e-4 && un < 1.0 - 1e-4 {
            aligned.push([um, un]);
            prev_m = um;
            prev_n = un;
        }
    }

    seam.anchors = aligned;
    seam.anchors.len()
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{MeshMode, NamedEdge, NotchShape, NotchSpec, PanelSpecV2, SeamTape};
    use garment_mesh::mesh_panel;

    fn make_rect_mesh(id: &str, w: f32, h: f32) -> PanelMesh {
        let spec = PanelSpecV2 {
            id: id.into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 20.0,
            mesh_mode: MeshMode::Tri,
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
            ..Default::default()
        };
        mesh_panel(&spec).unwrap()
    }

    #[test]
    fn mn_seam_with_notch_anchors_and_zero_color_conflicts() {
        let p_a = make_rect_mesh("front", 0.20, 0.20);
        let p_b = make_rect_mesh("yoke", 0.20, 0.10);
        let p_c = make_rect_mesh("back", 0.20, 0.30);

        let off_a = 0u32;
        let off_b = p_a.uv.len() as u32;
        let off_c = off_b + p_b.uv.len() as u32;

        let mut offsets = GarmentPanelOffsets {
            panel_vertex_offsets: HashMap::new(),
            panel_meshes: HashMap::new(),
        };
        offsets.panel_vertex_offsets.insert("front".into(), off_a);
        offsets.panel_vertex_offsets.insert("yoke".into(), off_b);
        offsets.panel_vertex_offsets.insert("back".into(), off_c);
        offsets.panel_meshes.insert("front".into(), p_a);
        offsets.panel_meshes.insert("yoke".into(), p_b);
        offsets.panel_meshes.insert("back".into(), p_c);

        // 2:1 M:N seam (front.right + yoke.right sewn to back.left) with notch anchor [0.6667, 0.50]
        let seam = SeamSpecV2 {
            id: "side_mn".into(),
            side_m: vec![
                EdgeRef { panel: "front".into(), edge: "right".into(), t0: 0.0, t1: 1.0, ..Default::default() },
                EdgeRef { panel: "yoke".into(), edge: "right".into(), t0: 0.0, t1: 1.0, ..Default::default() },
            ],
            side_n: vec![EdgeRef { panel: "back".into(), edge: "left".into(), t0: 0.0, t1: 1.0, ..Default::default() }],
            reverse: ReverseMode::Reversed,
            anchors: vec![[0.6667, 0.50]],
            seam_type: SeamType::Turned,
            fold_angle_deg: 0.0,
            fold_strength: 80.0,
            tension: None,
            sublayer: SublayerOrder::Front,
            tape: Some(SeamTape { stiffness: 10000.0, width_mm: 10.0 }),
            weld: true,
            add_bend_across_weld: true,
            compliance: 1e-5,
            ..Default::default()
        };
        let elastic = ElasticSpec {
            id: "waist_elastic".into(),
            panel: "front".into(),
            edge_or_line: "bottom".into(),
            t0: 0.0,
            t1: 1.0,
            ratio: 0.55,
            strength: 50.0,
            refine_particle_distance_mm: None,
        };

        let compiled = compile_seams_and_elastics(&[seam], &[elastic], &offsets).unwrap();
        assert!(!compiled.seam_constraints.is_empty());
        assert!(!compiled.weld_pairs.is_empty());
        assert!(compiled.seam_constraints.iter().any(|c| c.is_taped == 1));
        assert!(compiled.seam_constraints.iter().any(|c| c.is_elastic == 1));
        assert!(compiled.seam_constraints.iter().any(|c| c.sublayer_bias == 1));

        // Verify notch anchor accuracy
        assert!((map_via_anchors(0.6667, &[[0.6667, 0.50]]) - 0.50).abs() < 1e-5);

        // Graph color all seam constraints and assert ZERO vertex conflicts per batch (GPU invariant!)
        let colored = color_constraints(compiled.seam_constraints, |c| vec![c.v_a, c.v_b]);
        assert_eq!(verify_zero_color_conflicts(&colored, |c| vec![c.v_a, c.v_b]), 0);
        assert!(colored.batches.len() <= 16);
    }

    #[test]
    fn negative_invalid_seam_fails_explicitly() {
        let p_a = make_rect_mesh("front", 0.20, 0.20);
        let mut offsets = GarmentPanelOffsets {
            panel_vertex_offsets: HashMap::from([("front".into(), 0)]),
            panel_meshes: HashMap::from([("front".into(), p_a)]),
        };
        let bad_seam = SeamSpecV2 {
            id: "bad_edge".into(),
            side_m: vec![EdgeRef { panel: "front".into(), edge: "missing_edge".into(), t0: 0.0, t1: 1.0, ..Default::default() }],
            side_n: vec![EdgeRef { panel: "front".into(), edge: "left".into(), t0: 0.0, t1: 1.0, ..Default::default() }],
            reverse: ReverseMode::Forward,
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
        };
        assert!(matches!(
            compile_seams_and_elastics(&[bad_seam], &[], &offsets),
            Err(SeamError::UnknownEdge { .. })
        ));
        let _ = &mut offsets;
    }

    #[test]
    fn internal_line_sewing_patch_pocket_to_bodice() {
        // Host bodice with an internal pocket-attachment line across its front interior
        let bodice_spec = PanelSpecV2 {
            id: "bodice_front".into(),
            fabric: "cotton_poplin".into(),
            particle_distance_mm: 20.0,
            outer_loop: vec![[0.0, 0.0], [0.30, 0.0], [0.30, 0.40], [0.0, 0.40]],
            named_edges: vec![
                NamedEdge { name: "bottom".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "right".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "top".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "left".into(), vertex_indices: vec![3, 0] },
            ],
            internal_lines: vec![InternalLine {
                id: "pocket_attach_u".into(),
                points_2d: vec![[0.08, 0.25], [0.08, 0.12], [0.20, 0.12], [0.20, 0.25]],
                fold_angle_deg: None,
                fold_strength: 0.0,
            }],
            ..Default::default()
        };
        let pocket_spec = PanelSpecV2 {
            id: "patch_pocket".into(),
            fabric: "denim_12oz".into(),
            layer: 1,
            particle_distance_mm: 20.0,
            outer_loop: vec![[0.0, 0.0], [0.12, 0.0], [0.12, 0.13], [0.0, 0.13]],
            named_edges: vec![
                NamedEdge { name: "bottom".into(), vertex_indices: vec![0, 1] },
                NamedEdge { name: "right".into(), vertex_indices: vec![1, 2] },
                NamedEdge { name: "top".into(), vertex_indices: vec![2, 3] },
                NamedEdge { name: "left".into(), vertex_indices: vec![3, 0] },
            ],
            ..Default::default()
        };

        let bodice_mesh = mesh_panel(&bodice_spec).unwrap();
        let pocket_mesh = mesh_panel(&pocket_spec).unwrap();
        let pocket_off = bodice_mesh.uv.len() as u32;

        // 1. Direct compilation using conformal internal_line_verts on PanelMesh
        let offsets = GarmentPanelOffsets {
            panel_vertex_offsets: HashMap::from([
                ("bodice_front".into(), 0),
                ("patch_pocket".into(), pocket_off),
            ]),
            panel_meshes: HashMap::from([
                ("bodice_front".into(), bodice_mesh.clone()),
                ("patch_pocket".into(), pocket_mesh.clone()),
            ]),
        };

        let pocket_seam = SeamSpecV2 {
            id: "sew_patch_pocket".into(),
            side_m: vec![
                EdgeRef::boundary("patch_pocket", "left", 0.0, 1.0),
                EdgeRef::boundary("patch_pocket", "bottom", 0.0, 1.0),
                EdgeRef::boundary("patch_pocket", "right", 0.0, 1.0),
            ],
            side_n: vec![EdgeRef::internal_line("bodice_front", "pocket_attach_u", 0.0, 1.0)],
            reverse: ReverseMode::Forward,
            anchors: vec![],
            seam_type: SeamType::Flat,
            fold_angle_deg: 180.0,
            fold_strength: 30.0,
            tension: None,
            sublayer: SublayerOrder::Front,
            tape: None,
            weld: false,
            add_bend_across_weld: false,
            compliance: 1e-5,
            ..Default::default()
        };

        let compiled =
            compile_seams_and_elastics(std::slice::from_ref(&pocket_seam), &[], &offsets).unwrap();
        assert!(compiled.seam_constraints.len() >= 10, "expected stitch pairs along full U-shaped internal line");
        assert!(
            compiled.seam_constraints.iter().all(|c| c.v_a >= pocket_off && c.v_b < pocket_off),
            "expected pocket vertices stitched to bodice interior vertices"
        );

        // 2. Fallback UV-proximity resolution when internal_line_verts is cleared on PanelMesh
        let mut bodice_mesh_no_cache = bodice_mesh;
        bodice_mesh_no_cache.internal_line_verts.clear();
        let fallback_verts = resolve_internal_line_vertices(
            &bodice_mesh_no_cache,
            &bodice_spec.internal_lines[0],
            bodice_spec.particle_distance_mm,
        );
        assert!(fallback_verts.len() >= 10, "UV proximity resolution must find ordered vertices along internal line");

        let offsets_no_cache = GarmentPanelOffsets {
            panel_vertex_offsets: HashMap::from([
                ("bodice_front".into(), 0),
                ("patch_pocket".into(), pocket_off),
            ]),
            panel_meshes: HashMap::from([
                ("bodice_front".into(), bodice_mesh_no_cache),
                ("patch_pocket".into(), pocket_mesh),
            ]),
        };
        let specs = HashMap::from([
            ("bodice_front".into(), bodice_spec),
            ("patch_pocket".into(), pocket_spec),
        ]);
        let compiled_fallback =
            compile_seams_with_specs(&[pocket_seam], &[], &[], &offsets_no_cache, &specs).unwrap();
        assert!(compiled_fallback.seam_constraints.len() >= 10);
        assert!(
            compiled_fallback
                .seam_constraints
                .iter()
                .all(|c| c.v_a >= pocket_off && c.v_b < pocket_off)
        );
    }

    #[test]
    fn remap_topology_after_cut_panel_by_line_handles_splits_overlaps_and_removals() {
        // Simulate cutting panel "front" horizontally at t=0.4 along its "right" and "left" edges:
        // - front.right [0.0, 0.4] -> front_bot.right [0.0, 1.0]
        // - front.right [0.4, 1.0] -> front_top.right [0.0, 1.0]
        // - front.left  [0.0, 0.4] -> front_bot.left  [0.0, 1.0] (reversed!)
        // - front.left  [0.4, 1.0] -> front_top.left  [0.0, 1.0]
        // - front.bottom [0.0, 1.0] -> front_bot.bottom [0.0, 1.0]
        // - front.obsolete_dart removed
        let report = TopologyRemapReport {
            op: "cut_panel_by_line".into(),
            remapped_edges: vec![
                EdgeRemapEntry {
                    old_panel: "front".into(),
                    old_edge: "right".into(),
                    old_t0: 0.0,
                    old_t1: 0.4,
                    new_panel: "front_bot".into(),
                    new_edge: "right".into(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                },
                EdgeRemapEntry {
                    old_panel: "front".into(),
                    old_edge: "right".into(),
                    old_t0: 0.4,
                    old_t1: 1.0,
                    new_panel: "front_top".into(),
                    new_edge: "right".into(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                },
                EdgeRemapEntry {
                    old_panel: "front".into(),
                    old_edge: "left".into(),
                    old_t0: 0.0,
                    old_t1: 0.4,
                    new_panel: "front_bot".into(),
                    new_edge: "left".into(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: true,
                },
                EdgeRemapEntry {
                    old_panel: "front".into(),
                    old_edge: "bottom".into(),
                    old_t0: 0.0,
                    old_t1: 1.0,
                    new_panel: "front_bot".into(),
                    new_edge: "bottom".into(),
                    new_t0: 0.0,
                    new_t1: 1.0,
                    reversed: false,
                },
            ],
            removed_edges: vec![("front".into(), "obsolete_dart".into())],
            warnings: vec![],
        };

        // Seam 1: partial interval [0.2, 0.7] across the split at 0.4
        let mut seams = vec![
            SeamSpecV2 {
                id: "side_seam".into(),
                side_m: vec![EdgeRef::boundary("front", "right", 0.2, 0.7)],
                side_n: vec![EdgeRef::boundary("back", "left", 0.0, 1.0)],
                reverse: ReverseMode::Forward,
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
            },
            // Seam 2: references reversed fragment [0.0, 0.2] on front.left
            SeamSpecV2 {
                id: "cf_lower".into(),
                side_m: vec![EdgeRef::boundary("front", "left", 0.0, 0.2)],
                side_n: vec![EdgeRef::boundary("front_mirror", "right", 0.0, 1.0)],
                reverse: ReverseMode::Forward,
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
            },
            // Seam 3: references removed edge -> should be dropped with warning
            SeamSpecV2 {
                id: "dart_seam".into(),
                side_m: vec![EdgeRef::boundary("front", "obsolete_dart", 0.0, 1.0)],
                side_n: vec![EdgeRef::boundary("back", "left", 0.0, 1.0)],
                reverse: ReverseMode::Forward,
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
            },
        ];

        let mut elastics = vec![ElasticSpec {
            id: "hem_elastic".into(),
            panel: "front".into(),
            edge_or_line: "bottom".into(),
            t0: 0.1,
            t1: 0.9,
            ratio: 0.7,
            strength: 40.0,
            refine_particle_distance_mm: None,
        }];

        let mut trims = vec![TrimSpec::Zipper {
            id: "side_zip".into(),
            side_m: vec![EdgeRef::boundary("front", "right", 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary("back", "left", 0.0, 1.0)],
            reverse: ReverseMode::Forward,
            pull_progress: 0.8,
            teeth_stiffness: 5000.0,
            tape_width_mm: 10.0,
            closed_offset_mm: 1.5,
        }];

        let stats = remap_topology_after_edit(&mut seams, &mut elastics, &mut trims, &report);

        assert_eq!(stats.seams_updated, 2);
        assert_eq!(stats.seams_split, 1);
        assert_eq!(stats.seams_removed, 1);
        assert_eq!(stats.elastics_updated, 1);
        assert_eq!(stats.trims_updated, 1);
        assert!(!stats.warnings.is_empty());

        // Verify side_seam split with exact linear interval mapping:
        // [0.2, 0.4] inside [0.0, 0.4] -> [0.5, 1.0] on front_bot.right
        // [0.4, 0.7] inside [0.4, 1.0] -> [0.0, 0.5] on front_top.right
        assert_eq!(seams.len(), 2);
        let side = &seams[0];
        assert_eq!(side.side_m.len(), 2);
        assert_eq!(side.side_m[0].panel, "front_bot");
        assert!((side.side_m[0].t0 - 0.5).abs() < 1e-5);
        assert!((side.side_m[0].t1 - 1.0).abs() < 1e-5);
        assert_eq!(side.side_m[1].panel, "front_top");
        assert!((side.side_m[1].t0 - 0.0).abs() < 1e-5);
        assert!((side.side_m[1].t1 - 0.5).abs() < 1e-5);
        side.validate().unwrap();

        // Verify reversed fragment flipped ReverseMode and mapped [0.0, 0.2] in [0.0, 0.4] -> [0.5, 1.0]
        let cf = &seams[1];
        assert_eq!(cf.reverse, ReverseMode::Reversed);
        assert_eq!(cf.side_m[0].panel, "front_bot");
        assert!((cf.side_m[0].t0 - 0.5).abs() < 1e-5);
        assert!((cf.side_m[0].t1 - 1.0).abs() < 1e-5);
        cf.validate().unwrap();

        // Verify elastic remapped to front_bot.bottom
        assert_eq!(elastics.len(), 1);
        assert_eq!(elastics[0].panel, "front_bot");
        assert_eq!(elastics[0].edge_or_line, "bottom");
        elastics[0].validate().unwrap();

        // Verify zipper split into 2 ordered sub-segments on side_m
        assert_eq!(trims.len(), 1);
        if let TrimSpec::Zipper { side_m, .. } = &trims[0] {
            assert_eq!(side_m.len(), 2);
            assert_eq!(side_m[0].panel, "front_bot");
            assert_eq!(side_m[1].panel, "front_top");
        } else {
            panic!("expected Zipper trim");
        }
        trims[0].validate().unwrap();
    }

    #[test]
    fn sync_seam_anchors_from_paired_notches() {
        let mut armhole_panel = PanelSpecV2 {
            id: "bodice".into(),
            outer_loop: vec![[0.0, 0.0], [0.25, 0.0], [0.25, 0.40], [0.0, 0.40]],
            named_edges: vec![
                NamedEdge { name: "armhole".into(), vertex_indices: vec![1, 2] },
            ],
            notches: vec![
                NotchSpec {
                    id: "front_single".into(),
                    edge: "armhole".into(),
                    u: 0.25,
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 1,
                    shape: NotchShape::Slit,
                },
                NotchSpec {
                    id: "back_double".into(),
                    edge: "armhole".into(),
                    u: 0.72,
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 2,
                    shape: NotchShape::Slit,
                },
            ],
            ..Default::default()
        };
        let sleeve_panel = PanelSpecV2 {
            id: "sleeve".into(),
            outer_loop: vec![[0.0, 0.0], [0.20, 0.0], [0.20, 0.44], [0.0, 0.44]],
            named_edges: vec![
                NamedEdge { name: "cap".into(), vertex_indices: vec![3, 0] },
            ],
            notches: vec![
                // Sleeve cap has slightly eased fullness, so notches sit at u=0.28 (single) and u=0.76 (double)
                NotchSpec {
                    id: "cap_front".into(),
                    edge: "cap".into(),
                    u: 0.28,
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 1,
                    shape: NotchShape::Slit,
                },
                NotchSpec {
                    id: "cap_back".into(),
                    edge: "cap".into(),
                    u: 0.76,
                    depth_mm: 4.0,
                    width_mm: 3.0,
                    count: 2,
                    shape: NotchShape::Slit,
                },
            ],
            ..Default::default()
        };
        // Add an extra unpaired triple notch on bodice to ensure matching-by-count ignores unpaired counts
        armhole_panel.notches.push(NotchSpec {
            id: "shoulder_mark".into(),
            edge: "armhole".into(),
            u: 0.50,
            depth_mm: 4.0,
            width_mm: 3.0,
            count: 3,
            shape: NotchShape::VNotch,
        });

        let panels = HashMap::from([
            ("bodice".into(), armhole_panel),
            ("sleeve".into(), sleeve_panel),
        ]);

        let mut seam = SeamSpecV2 {
            id: "set_in_sleeve".into(),
            side_m: vec![EdgeRef::boundary("bodice", "armhole", 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary("sleeve", "cap", 0.0, 1.0)],
            reverse: ReverseMode::Forward,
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
        };

        let count = sync_seam_anchors_from_notches(&mut seam, &panels);
        assert_eq!(count, 2);
        assert_eq!(seam.anchors.len(), 2);
        assert!((seam.anchors[0][0] - 0.25).abs() < 1e-4);
        assert!((seam.anchors[0][1] - 0.28).abs() < 1e-4);
        assert!((seam.anchors[1][0] - 0.72).abs() < 1e-4);
        assert!((seam.anchors[1][1] - 0.76).abs() < 1e-4);
        seam.validate().unwrap();
    }
}
