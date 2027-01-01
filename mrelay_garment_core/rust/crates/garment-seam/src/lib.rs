use garment_ir::{
    BendConstraintPod, ButtonConstraintPod, EdgeRef, ElasticSpec, ReverseMode, SeamConstraintPod,
    SeamSpecV2, SeamType, SublayerOrder, TrimSpec,
};
use garment_mesh::PanelMesh;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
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

fn extract_chain_with_arclen(
    seam_id: &str,
    refs: &[EdgeRef],
    offsets: &GarmentPanelOffsets,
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
        let local_verts = mesh
            .named_edge_verts
            .get(&er.edge)
            .or_else(|| mesh.internal_line_verts.get(&er.edge))
            .ok_or_else(|| SeamError::UnknownEdge {
                seam: seam_id.into(),
                panel: er.panel.clone(),
                edge: er.edge.clone(),
            })?;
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
    compile_seams_elastics_and_trims(seams, elastics, &[], offsets)
}

/// Full compiler for M:N seams, Elastic bands, and P2 physical trims
/// (`Zipper`, `Piping`, `Puckering`, `ButtonPair`).
pub fn compile_seams_elastics_and_trims(
    seams: &[SeamSpecV2],
    elastics: &[ElasticSpec],
    trims: &[TrimSpec],
    offsets: &GarmentPanelOffsets,
) -> Result<CompiledSeams, SeamError> {
    let mut out = CompiledSeams::default();

    for seam in seams {
        seam.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;

        let chain_m = extract_chain_with_arclen(&seam.id, &seam.side_m, offsets)?;
        let mut chain_n = extract_chain_with_arclen(&seam.id, &seam.side_n, offsets)?;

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

        // Emit stitch constraints from every M vertex to its anchor-mapped N vertex (plus N->M coverage)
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

        // Seam fold metadata (Turned = 0 deg flat fold, Flat = 180 deg, Custom = fold_angle_deg)
        let target_angle_rad = match seam.seam_type {
            SeamType::Flat => std::f32::consts::PI,
            SeamType::Turned => 0.0,
            SeamType::Custom => seam.fold_angle_deg.to_radians(),
        };
        if seam.fold_strength > 0.0 && chain_m.len() >= 2 && chain_n.len() >= 2 {
            for w in chain_m.windows(2) {
                let vn0 = nearest_vertex_at_u(&chain_n, map_via_anchors(w[0].1, &seam.anchors));
                let vn1 = nearest_vertex_at_u(&chain_n, map_via_anchors(w[1].1, &seam.anchors));
                if w[0].0 != w[1].0 && vn0 != vn1 && w[0].0 != vn0 && w[1].0 != vn1 {
                    out.seam_fold_bends.push(BendConstraintPod {
                        v: [w[0].0, w[1].0, vn0, vn1],
                        rest_angle: target_angle_rad,
                        bend_stiff: 0.05 * (seam.fold_strength / 100.0),
                        buckling_angle_rad: std::f32::consts::PI,
                        buckling_stiffness: 1.0,
                        plastic_thresh_rad: std::f32::consts::PI,
                        plastic_rate: 0.0,
                        plastic_hardening: 0.0,
                        is_seam_fold: 1,
                        fold_strength: seam.fold_strength,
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
        };
        let chain = extract_chain_with_arclen(&el.id, &[er], offsets)?;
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
                let chain_m = extract_chain_with_arclen(id, side_m, offsets)?;
                let mut chain_n = extract_chain_with_arclen(id, side_n, offsets)?;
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
                };
                let chain = extract_chain_with_arclen(id, &[er], offsets)?;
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
                };
                let chain = extract_chain_with_arclen(id, &[er], offsets)?;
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
    use garment_ir::{MeshMode, NamedEdge, PanelSpecV2, SeamTape};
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
                EdgeRef { panel: "front".into(), edge: "right".into(), t0: 0.0, t1: 1.0 },
                EdgeRef { panel: "yoke".into(), edge: "right".into(), t0: 0.0, t1: 1.0 },
            ],
            side_n: vec![EdgeRef { panel: "back".into(), edge: "left".into(), t0: 0.0, t1: 1.0 }],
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
            side_m: vec![EdgeRef { panel: "front".into(), edge: "missing_edge".into(), t0: 0.0, t1: 1.0 }],
            side_n: vec![EdgeRef { panel: "front".into(), edge: "left".into(), t0: 0.0, t1: 1.0 }],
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
        };
        assert!(matches!(
            compile_seams_and_elastics(&[bad_seam], &[], &offsets),
            Err(SeamError::UnknownEdge { .. })
        ));
        let _ = &mut offsets;
    }
}
