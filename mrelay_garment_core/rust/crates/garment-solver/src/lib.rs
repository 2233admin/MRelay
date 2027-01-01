pub mod adjoint;
pub mod avbd;
pub mod contact_v3;
pub mod cuda_backend;
pub mod kernels_cpu;
pub mod lbvh;
pub mod math;

use cuda_backend::ComputeBackendKind;
use garment_ir::{
    AdjointSensitivityReport, AttachConstraintPod, AvatarSpec, BendConstraintPod,
    ButtonConstraintPod, DiagnosticsPod, FabricPhysicsV2, PinSpec, PressureZoneSpec,
    SeamConstraintPod, SolverConfigV3, SolverParadigm, SolverParamsPod, SteamZoneSpec, TackKind,
    TackSpec, TriCraftPod, TriStvkConstraintPod,
};
use garment_mesh::PanelMesh;
use garment_seam::{ColoredConstraints, CompiledSeams, color_constraints};
use kernels_cpu::{
    apply_pressure_and_volume_constraints, apply_solidify_angle_retention,
    apply_solidify_shape_retention, compute_bend_buckling_deltas, compute_pressure_zone_volume,
    compute_seam_deltas, compute_tri_stvk_deltas, project_attach, project_bend_buckling,
    project_button, project_pin_tack, project_seam, project_tri_stvk, resolve_body_collisions,
    resolve_self_collisions_layer_shock, signed_dihedral_angle,
};
use lbvh::{Aabb, MortonLbvh};
use math::{add, norm, scale, sub};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;
use thiserror::Error;

const PAR_BATCH_THRESHOLD: usize = 64;

/// Compiled MD Pin or Panel-to-Avatar Tack constraint enforced in both XPBD and AVBD solvers.
#[derive(Debug, Clone, Copy)]
pub struct CompiledPinTack {
    pub cloth_v: u32,
    pub target: [f32; 3],
    pub rest_len_m: f32,
    pub stiffness: f32,
    pub is_pin: bool,
}

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("non-finite vertex position at index {0}")]
    NonFinitePosition(usize),
    #[error("invalid solver parameter: {0}")]
    InvalidParam(String),
    #[error("empty garment mesh")]
    EmptyMesh,
}

/// Disjoint-index wrapper used ONLY inside conflict-free `ColorBatch` parallel Gauss-Seidel passes.
/// Safety invariant: `garment_seam::color_constraints` guarantees no two items in a single `ColorBatch`
/// share any vertex index, and each item validates distinct local vertex indices before mutating.
#[derive(Clone, Copy)]
struct SyncPosPtr {
    ptr: *mut [f32; 3],
    len: usize,
}
// SAFETY: Used strictly for disjoint-index mutations across conflict-free color batches.
unsafe impl Send for SyncPosPtr {}
unsafe impl Sync for SyncPosPtr {}

impl SyncPosPtr {
    #[inline]
    fn from_slice(s: &mut [[f32; 3]]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
        }
    }

    #[inline]
    unsafe fn read(&self, idx: usize) -> [f32; 3] {
        debug_assert!(idx < self.len);
        unsafe { *self.ptr.add(idx) }
    }

    #[inline]
    unsafe fn write(&self, idx: usize, val: [f32; 3]) {
        debug_assert!(idx < self.len);
        unsafe {
            *self.ptr.add(idx) = val;
        }
    }
}

/// Complete high-performance Vellum + CLO 3D + 2026–2027 AVBD-Schur-PAA Cloth Solver state.
pub struct GarmentSolver {
    pub backend: ComputeBackendKind,
    pub config_v3: SolverConfigV3,
    pub params: SolverParamsPod,
    pub diagnostics: DiagnosticsPod,
    pub pos: Vec<[f32; 3]>,
    pub prev_pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub inv_mass: Vec<f32>,
    /// Per-vertex MD Deactivate mask (`true` = skipped during integration and collision).
    /// Frozen vertices have `inv_mass == 0.0` and `vertex_deactivated == false` so they remain active obstacles.
    pub vertex_deactivated: Vec<bool>,
    pub coll_radius: Vec<f32>,
    pub layers: Vec<i32>,
    pub panel_ids: Vec<u32>,
    pub panel_name_to_id: HashMap<String, u32>,
    pub(crate) panel_grain_rad: Vec<f32>,
    pub(crate) panel_density_gsm: Vec<f32>,
    pub(crate) panel_solidify_angle_strength: Vec<f32>,
    pub triangles: Vec<[u32; 3]>,
    pub unique_edges: Vec<[u32; 2]>,
    pub tri_craft: Vec<TriCraftPod>,
    pub solidify_rest_pos: Vec<[f32; 3]>,
    pub tri_constraints: ColoredConstraints<TriStvkConstraintPod>,
    pub bend_constraints: ColoredConstraints<BendConstraintPod>,
    pub seam_constraints: ColoredConstraints<SeamConstraintPod>,
    pub button_constraints: Vec<ButtonConstraintPod>,
    pub attach_constraints: Vec<AttachConstraintPod>,
    pub pin_tacks: Vec<CompiledPinTack>,
    pub pressure_zones: Vec<PressureZoneSpec>,
    pub pressure_zone_rest_volumes: Vec<f32>,
    pub weld_pairs: Vec<(u32, u32)>,
    pub welded: bool,
    pub steam_zones_applied: u32,
    pub body_verts: Vec<[f32; 3]>,
    pub body_tris: Vec<[u32; 3]>,
    body_bvh: MortonLbvh,
    pub(crate) avbd_state: avbd::AvbdSolverState,
}

fn extract_unique_edges(tris: &[[u32; 3]]) -> Vec<[u32; 2]> {
    let mut set: HashSet<(u32, u32)> = HashSet::with_capacity(tris.len() * 2);
    for &[a, b, c] in tris {
        if a == b || b == c || c == a {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            set.insert(key);
        }
    }
    let mut edges: Vec<[u32; 2]> = set.into_iter().map(|(u, v)| [u, v]).collect();
    edges.sort_unstable();
    edges
}

/// Build an orthotropic `TriStvkConstraintPod` from 2D rest UVs rotated by `grain_deg` and scaled by shrinkage.
pub fn build_tri_stvk_pod(
    v: [u32; 3],
    panel_id: u32,
    uv: &[[f32; 2]],
    fabric: &FabricPhysicsV2,
    stretch_scale: f32,
    shrink_w_mod: f32,
    shrink_f_mod: f32,
) -> Option<TriStvkConstraintPod> {
    let g = fabric.grain_deg.to_radians();
    let (sg, cg) = g.sin_cos();
    let sw = (fabric.shrinkage_warp * 0.01 * shrink_w_mod).max(0.5);
    let sf = (fabric.shrinkage_weft * 0.01 * shrink_f_mod).max(0.5);
    let to_mat = |p: [f32; 2]| -> [f32; 2] {
        [
            (p[0] * cg + p[1] * sg) * sw,
            (-p[0] * sg + p[1] * cg) * sf,
        ]
    };
    let u0 = to_mat(uv[v[0] as usize]);
    let u1 = to_mat(uv[v[1] as usize]);
    let u2 = to_mat(uv[v[2] as usize]);

    let du1 = u1[0] - u0[0];
    let dv1 = u1[1] - u0[1];
    let du2 = u2[0] - u0[0];
    let dv2 = u2[1] - u0[1];
    let det = du1 * dv2 - du2 * dv1;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let dm_inv = [
        dv2 * inv_det,
        -dv1 * inv_det,
        -du2 * inv_det,
        du1 * inv_det,
    ];
    Some(TriStvkConstraintPod {
        v,
        panel_id,
        dm_inv,
        rest_area: 0.5 * det.abs(),
        stretch_warp: fabric.stretch_warp * stretch_scale,
        stretch_weft: fabric.stretch_weft * stretch_scale,
        shear: fabric.shear * stretch_scale,
        poisson: fabric.poisson_ratio,
        comp_ratio: fabric.compression_stiffness,
        strain_limit_u: fabric.strain_limit_warp,
        strain_limit_v: fabric.strain_limit_weft,
    })
}

/// Extract dihedral bending constraints for all interior shared edges of a triangle mesh,
/// applying MD `InternalLine` fold angles & strengths along conformal internal line edges
/// with coherent UV-oriented `(opp_left, opp_right)` hinge ordering.
#[allow(clippy::type_complexity)]
fn build_interior_bends(
    tris: &[[u32; 3]],
    uv: &[[f32; 2]],
    pos: &[[f32; 3]],
    fabric: &FabricPhysicsV2,
    bend_scales: &[f32],
    internal_fold_edges: &HashMap<(u32, u32), (u32, u32, f32, f32)>,
    v_offset: u32,
) -> Vec<BendConstraintPod> {
    let mut edge_map: HashMap<(u32, u32), Vec<(u32, usize)>> = HashMap::new();
    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        for (e0, e1, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = if e0 < e1 { (e0, e1) } else { (e1, e0) };
            edge_map.entry(key).or_default().push((opp, ti));
        }
    }
    let g = fabric.grain_deg.to_radians();
    let (sg, cg) = g.sin_cos();
    let mut bends = Vec::new();
    let mut edge_entries: Vec<_> = edge_map.into_iter().collect();
    edge_entries.sort_unstable_by_key(|(k, _)| *k);
    for ((e0, e1), adj) in edge_entries {
        if adj.len() != 2 {
            continue;
        }
        let (opp0, t0) = adj[0];
        let (opp1, t1) = adj[1];
        if opp0 == opp1 || opp0 == e0 || opp0 == e1 || opp1 == e0 || opp1 == e1 {
            continue;
        }
        let du = uv[e1 as usize][0] - uv[e0 as usize][0];
        let dv = uv[e1 as usize][1] - uv[e0 as usize][1];
        let gu = du * cg + dv * sg;
        let gv = -du * sg + dv * cg;
        let len = gu.hypot(gv).max(1e-8);
        let cos2 = (gv / len).powi(2);
        let base_bend = fabric.bend_warp * cos2 + fabric.bend_weft * (1.0 - cos2);
        let z_scale = 0.5 * (bend_scales[t0] + bend_scales[t1]);

        if let Some(&(dir_u, dir_v, fold_angle_deg, fold_strength)) =
            internal_fold_edges.get(&(e0, e1))
            && fold_strength > 0.0
        {
            // Orient (opp_left, opp_right) consistently in 2D UV space around directed edge (dir_u -> dir_v)
            let ua = uv[dir_u as usize];
            let ub = uv[dir_v as usize];
            let uo0 = uv[opp0 as usize];
            let orient0 = (ub[0] - ua[0]) * (uo0[1] - ua[1]) - (ub[1] - ua[1]) * (uo0[0] - ua[0]);
            let (opp_left, opp_right) = if orient0 >= 0.0 {
                (opp0, opp1)
            } else {
                (opp1, opp0)
            };
            let p0 = pos[dir_u as usize];
            let p1 = pos[dir_v as usize];
            // Regularize away from the +-pi antipodal branch cut (fold_angle_deg = 0 / 360)
            // where flat panels (phi ~= 0) flip sign arbitrarily and punch knife-edge ridges
            // across adjacent garment layers.
            const MAX_INTERNAL_FOLD_RAD: f32 = 135.0_f32.to_radians();
            let rest_angle = (180.0 - fold_angle_deg)
                .to_radians()
                .clamp(-MAX_INTERNAL_FOLD_RAD, MAX_INTERNAL_FOLD_RAD);
            let fs = (fold_strength / 100.0).clamp(0.05, 2.0);
            let base = (base_bend * z_scale).max(0.008);
            let fold_stiff = (base * (1.0 + 4.5 * fs)).clamp(0.04 * fs, 0.22);
            bends.push(BendConstraintPod {
                v: [
                    v_offset + dir_u,
                    v_offset + dir_v,
                    v_offset + opp_left,
                    v_offset + opp_right,
                ],
                rest_angle,
                bend_stiff: fold_stiff,
                buckling_angle_rad: std::f32::consts::PI,
                buckling_stiffness: 1.0,
                plastic_thresh_rad: std::f32::consts::PI,
                plastic_rate: 0.0,
                plastic_hardening: 0.0,
                is_seam_fold: 1,
                fold_strength,
                rest_edge_len: norm(sub(p1, p0)).max(1e-4),
                _pad: [0.0; 2],
            });
            continue;
        }

        let p0 = pos[e0 as usize];
        let p1 = pos[e1 as usize];
        let p2 = pos[opp0 as usize];
        let p3 = pos[opp1 as usize];
        let rest_angle = signed_dihedral_angle(p0, p1, p2, p3).unwrap_or(0.0);

        bends.push(BendConstraintPod {
            v: [v_offset + e0, v_offset + e1, v_offset + opp0, v_offset + opp1],
            rest_angle,
            bend_stiff: base_bend * z_scale,
            buckling_angle_rad: fabric.buckling_ratio * std::f32::consts::FRAC_PI_2,
            buckling_stiffness: fabric.buckling_stiffness,
            plastic_thresh_rad: fabric.plasticity_threshold_deg.to_radians(),
            plastic_rate: fabric.plasticity_rate,
            plastic_hardening: fabric.plasticity_hardening,
            is_seam_fold: 0,
            fold_strength: 0.0,
            rest_edge_len: norm(sub(p1, p0)).max(1e-4),
            _pad: [0.0; 2],
        });
    }
    bends
}

impl GarmentSolver {
    pub fn from_panels(
        panels: &[PanelMesh],
        fabrics: &HashMap<String, FabricPhysicsV2>,
        compiled_seams: CompiledSeams,
    ) -> Result<Self, SolverError> {
        if panels.is_empty() {
            return Err(SolverError::EmptyMesh);
        }

        let mut pos: Vec<[f32; 3]> = Vec::new();
        let mut uv: Vec<[f32; 2]> = Vec::new();
        let mut vert_mass: Vec<f32> = Vec::new();
        let mut vert_fixed: Vec<bool> = Vec::new();
        let mut vertex_deactivated: Vec<bool> = Vec::new();
        let mut coll_radius: Vec<f32> = Vec::new();
        let mut layers: Vec<i32> = Vec::new();
        let mut panel_ids: Vec<u32> = Vec::new();
        let mut panel_name_to_id: HashMap<String, u32> = HashMap::new();
        let mut panel_grain_rad: Vec<f32> = Vec::with_capacity(panels.len());
        let mut panel_density_gsm: Vec<f32> = Vec::with_capacity(panels.len());
        let mut panel_solidify_angle_strength: Vec<f32> = Vec::with_capacity(panels.len());
        let mut all_tris: Vec<[u32; 3]> = Vec::new();
        let mut tri_craft: Vec<TriCraftPod> = Vec::new();
        let mut tri_pods: Vec<TriStvkConstraintPod> = Vec::new();
        let mut bend_pods: Vec<BendConstraintPod> = compiled_seams.seam_fold_bends;

        for (panel_idx, panel) in panels.iter().enumerate() {
            panel_name_to_id.insert(panel.panel_id.clone(), panel_idx as u32);
            let fabric = fabrics.get(&panel.fabric).cloned().unwrap_or_default();
            panel_grain_rad.push(fabric.grain_deg.to_radians());
            panel_density_gsm.push(fabric.density_gsm);
            let panel_solid_ang = panel.solidify_angle_strength.clamp(0.0, 1.0);
            panel_solidify_angle_strength.push(panel_solid_ang);

            let v_off = pos.len() as u32;
            let n_v = panel.pos_3d.len();
            let mut v_mass = vec![0.0_f32; n_v];
            let mut bend_scales = vec![1.0_f32; panel.triangles.len()];

            let strengthen_stretch = if panel.strengthened {
                panel.strengthen_scale.clamp(1.0, 20.0)
            } else {
                1.0
            };
            let strengthen_bend = if panel.strengthened {
                panel.strengthen_scale.clamp(1.0, 20.0) * 4.0
            } else {
                1.0
            };
            let panel_shrink_w = panel.shrinkage_warp.clamp(0.5, 1.5);
            let panel_shrink_f = panel.shrinkage_weft.clamp(0.5, 1.5);
            let panel_solid = panel.solidify_strength.clamp(0.0, 1.0);

            for (ti, &[a, b, c]) in panel.triangles.iter().enumerate() {
                let zm = panel.tri_zone_mods.get(ti).cloned().unwrap_or_default();
                let solid = zm.solidify_strength.max(panel_solid).clamp(0.0, 1.0);
                // Solidify & Strengthen stiffen local bending to preserve sculptural creases/collars
                bend_scales[ti] =
                    zm.bend_scale * (1.0 + 7.0 * solid.max(panel_solid_ang)) * strengthen_bend;
                let g_tri = [v_off + a, v_off + b, v_off + c];
                all_tris.push(g_tri);
                tri_craft.push(TriCraftPod {
                    solidify_strength: solid,
                    pressure_pa: 0.0,
                    steam_relax: 0.0,
                    pressure_zone_id: -1,
                    _pad: [0.0; 4],
                });

                if let Some(mut pod) = build_tri_stvk_pod(
                    [a, b, c],
                    panel_idx as u32,
                    &panel.uv,
                    &fabric,
                    zm.stretch_scale * (1.0 + solid) * strengthen_stretch,
                    zm.shrinkage_warp * panel_shrink_w,
                    zm.shrinkage_weft * panel_shrink_f,
                ) {
                    pod.v = g_tri;
                    let tri_mass = pod.rest_area * (fabric.density_gsm * 1e-3);
                    v_mass[a as usize] += tri_mass / 3.0;
                    v_mass[b as usize] += tri_mass / 3.0;
                    v_mass[c as usize] += tri_mass / 3.0;
                    tri_pods.push(pod);
                }
            }

            let eff_thick_mm = fabric.thickness_collision_mm.max(panel.thickness_mm);
            let is_fixed = panel.frozen || panel.deactivated;
            for i in 0..n_v {
                let p = panel.pos_3d[i];
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(SolverError::NonFinitePosition(pos.len()));
                }
                pos.push(p);
                uv.push(panel.uv[i]);
                vert_mass.push(v_mass[i].max(1e-6));
                vert_fixed.push(is_fixed);
                vertex_deactivated.push(panel.deactivated);
                coll_radius.push((eff_thick_mm * 0.5e-3).max(2e-4));
                layers.push(panel.layer);
                panel_ids.push(panel_idx as u32);
            }

            // Collect conformal internal-line edges carrying non-zero fold strength in canonical ID order
            let mut internal_fold_edges: HashMap<(u32, u32), (u32, u32, f32, f32)> = HashMap::new();
            let mut fold_entries: Vec<(&String, &(f32, f32))> =
                panel.internal_line_folds.iter().collect();
            fold_entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
            for (il_id, &(fold_angle_deg, fold_strength)) in fold_entries {
                if fold_strength > 0.0
                    && let Some(chain) = panel.internal_line_verts.get(il_id)
                {
                    for w in chain.windows(2) {
                        let (u, v) = (w[0], w[1]);
                        if u != v {
                            let key = if u < v { (u, v) } else { (v, u) };
                            internal_fold_edges.insert(key, (u, v, fold_angle_deg, fold_strength));
                        }
                    }
                }
            }

            let panel_bends = build_interior_bends(
                &panel.triangles,
                &panel.uv,
                &panel.pos_3d,
                &fabric,
                &bend_scales,
                &internal_fold_edges,
                v_off,
            );
            bend_pods.extend(panel_bends);
        }

        // Apply P2 trim overrides (Piping cord collision radius + extra linear mass)
        for &(vi, radius_m) in &compiled_seams.piping_radius_overrides {
            let idx = vi as usize;
            if idx < coll_radius.len() {
                coll_radius[idx] = coll_radius[idx].max(radius_m);
            }
        }
        for &(vi, extra_kg) in &compiled_seams.extra_vertex_mass_kg {
            let idx = vi as usize;
            if idx < vert_mass.len() && extra_kg > 0.0 {
                vert_mass[idx] += extra_kg;
            }
        }
        let inv_mass: Vec<f32> = vert_mass
            .into_iter()
            .zip(vert_fixed.iter())
            .map(|(m, &fixed)| if fixed { 0.0 } else { 1.0 / m.max(1e-6) })
            .collect();

        let n_total = pos.len();
        let unique_edges = extract_unique_edges(&all_tris);
        let tri_constraints = color_constraints(tri_pods, |c| vec![c.v[0], c.v[1], c.v[2]]);
        let bend_constraints = color_constraints(bend_pods, |c| vec![c.v[0], c.v[1], c.v[2], c.v[3]]);
        let seam_constraints =
            color_constraints(compiled_seams.seam_constraints, |c| vec![c.v_a, c.v_b]);

        Ok(Self {
            backend: ComputeBackendKind::CpuRayon,
            config_v3: SolverConfigV3 {
                paradigm: SolverParadigm::XpbdLegacy,
                ..Default::default()
            },
            params: SolverParamsPod::default(),
            diagnostics: DiagnosticsPod::default(),
            prev_pos: pos.clone(),
            solidify_rest_pos: pos.clone(),
            vel: vec![[0.0; 3]; n_total],
            pos,
            uv,
            inv_mass,
            vertex_deactivated,
            coll_radius,
            layers,
            panel_ids,
            panel_name_to_id,
            panel_grain_rad,
            panel_density_gsm,
            panel_solidify_angle_strength,
            triangles: all_tris,
            unique_edges,
            tri_craft,
            tri_constraints,
            bend_constraints,
            seam_constraints,
            button_constraints: compiled_seams.button_constraints,
            attach_constraints: Vec::new(),
            pin_tacks: Vec::new(),
            pressure_zones: Vec::new(),
            pressure_zone_rest_volumes: Vec::new(),
            weld_pairs: compiled_seams.weld_pairs,
            welded: false,
            steam_zones_applied: 0,
            body_verts: Vec::new(),
            body_tris: Vec::new(),
            body_bvh: MortonLbvh::default(),
            avbd_state: avbd::AvbdSolverState::default(),
        })
    }

    pub fn set_body_collider(&mut self, verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]>) {
        let aabbs: Vec<Aabb> = tris
            .par_iter()
            .map(|&[a, b, c]| {
                Aabb::from_points(
                    &[verts[a as usize], verts[b as usize], verts[c as usize]],
                    0.002,
                )
            })
            .collect();
        self.body_bvh = MortonLbvh::build(&aabbs);
        self.body_verts = verts;
        self.body_tris = tris;
    }

    /// Install a custom `.obj` / triangle-mesh `AvatarSpec` as the active body collision collider.
    pub fn set_avatar_spec(&mut self, avatar: &AvatarSpec) -> Result<(), SolverError> {
        if avatar.custom_mesh_verts.is_empty() || avatar.custom_mesh_tris.is_empty() {
            return Ok(());
        }
        let n_v = avatar.custom_mesh_verts.len() as u32;
        for &[a, b, c] in &avatar.custom_mesh_tris {
            if a >= n_v || b >= n_v || c >= n_v {
                return Err(SolverError::InvalidParam(format!(
                    "avatar triangle index [{a}, {b}, {c}] out of bounds (verts={n_v})"
                )));
            }
        }
        self.set_body_collider(
            avatar.custom_mesh_verts.clone(),
            avatar.custom_mesh_tris.clone(),
        );
        Ok(())
    }

    fn nearest_vertex_on_panel(&self, panel_id: &str, target_uv: [f32; 2]) -> Option<usize> {
        let &pid = self.panel_name_to_id.get(panel_id)?;
        let mut best_vi = None;
        let mut best_d2 = f32::INFINITY;
        for (vi, &p) in self.panel_ids.iter().enumerate() {
            if p != pid {
                continue;
            }
            let du = self.uv[vi][0] - target_uv[0];
            let dv = self.uv[vi][1] - target_uv[1];
            let d2 = du * du + dv * dv;
            if d2 < best_d2 {
                best_d2 = d2;
                best_vi = Some(vi);
            }
        }
        best_vi
    }

    /// Compile and register MD `PinSpec` and `TackSpec` constraints for both XPBD and AVBD solvers.
    /// - `PinSpec`: holds nearest panel UV vertex to `target_xyz` (or its current 3D position).
    /// - `TackKind::PanelToPanel`: compiled into stiff `SeamConstraintPod` with `rest_len = rest_length_mm * 1e-3`.
    /// - `TackKind::PanelToAvatar`: compiled into stiff `CompiledPinTack` anchoring to `avatar_xyz`.
    pub fn set_pins_and_tacks(
        &mut self,
        pins: &[PinSpec],
        tacks: &[TackSpec],
    ) -> Result<usize, SolverError> {
        for pin in pins {
            pin.validate()
                .map_err(|e| SolverError::InvalidParam(e.to_string()))?;
        }
        for tack in tacks {
            tack.validate()
                .map_err(|e| SolverError::InvalidParam(e.to_string()))?;
        }

        self.pin_tacks.clear();
        let mut added = 0usize;
        let mut new_seams: Vec<SeamConstraintPod> = Vec::new();

        for pin in pins {
            if !pin.enabled {
                continue;
            }
            if let Some(vi) = self.nearest_vertex_on_panel(&pin.panel_id, pin.uv) {
                let target = pin.target_xyz.unwrap_or(self.pos[vi]);
                self.pin_tacks.push(CompiledPinTack {
                    cloth_v: vi as u32,
                    target,
                    rest_len_m: 0.0,
                    stiffness: pin.stiffness.max(1_000.0),
                    is_pin: true,
                });
                added += 1;
            }
        }

        for tack in tacks {
            if !tack.enabled {
                continue;
            }
            let Some(va) = self.nearest_vertex_on_panel(&tack.panel_a, tack.uv_a) else {
                continue;
            };
            match tack.kind {
                TackKind::PanelToPanel => {
                    if let (Some(pb), Some(uv_b)) = (tack.panel_b.as_deref(), tack.uv_b)
                        && let Some(vb) = self.nearest_vertex_on_panel(pb, uv_b)
                        && va != vb
                    {
                        new_seams.push(SeamConstraintPod {
                            v_a: va as u32,
                            v_b: vb as u32,
                            rest_len: tack.rest_length_mm * 1e-3,
                            compliance: (1.0 / tack.stiffness.max(100.0)).min(1e-6),
                            tension_ratio: 1.0,
                            sublayer_bias: 0,
                            is_elastic: 0,
                            is_taped: 0,
                            weld_ready: 0,
                            _pad: [0; 3],
                        });
                        added += 1;
                    }
                }
                TackKind::PanelToAvatar => {
                    if let Some(avatar_xyz) = tack.avatar_xyz {
                        self.pin_tacks.push(CompiledPinTack {
                            cloth_v: va as u32,
                            target: avatar_xyz,
                            rest_len_m: tack.rest_length_mm * 1e-3,
                            stiffness: tack.stiffness.max(1_000.0),
                            is_pin: false,
                        });
                        added += 1;
                    }
                }
            }
        }

        if !new_seams.is_empty() {
            let mut all_seams = self.seam_constraints.items.clone();
            all_seams.extend(new_seams);
            self.seam_constraints = color_constraints(all_seams, |c| vec![c.v_a, c.v_b]);
        }

        Ok(added)
    }

    /// Apply MD radial `SteamZoneSpec` zones with C1 smoothstep falloff controlled by `hardness in [0, 1]`.
    pub fn apply_steam_zones(&mut self, zones: &[SteamZoneSpec]) -> Result<usize, SolverError> {
        for z in zones {
            z.validate()
                .map_err(|e| SolverError::InvalidParam(e.to_string()))?;
        }
        let mut total_affected = 0usize;
        for z in zones {
            let Some(&pid) = self.panel_name_to_id.get(&z.panel_id) else {
                continue;
            };
            let radius_m = (z.radius_mm * 1e-3).max(1e-4);
            let hardness = z.hardness.clamp(0.0, 1.0);
            let r_inner = radius_m * hardness;
            let weight_at = |uv_pt: [f32; 2]| -> f32 {
                let r = (uv_pt[0] - z.center_uv[0]).hypot(uv_pt[1] - z.center_uv[1]);
                if r >= radius_m {
                    0.0
                } else if r <= r_inner || (radius_m - r_inner) < 1e-6 {
                    1.0
                } else {
                    let t = ((r - r_inner) / (radius_m - r_inner)).clamp(0.0, 1.0);
                    1.0 - t * t * (3.0 - 2.0 * t)
                }
            };

            let mut zone_hits = 0usize;
            for (ti, tc) in self.tri_constraints.items.iter_mut().enumerate() {
                if tc.panel_id != pid {
                    continue;
                }
                let u0 = self.uv[tc.v[0] as usize];
                let u1 = self.uv[tc.v[1] as usize];
                let u2 = self.uv[tc.v[2] as usize];
                let c_uv = [
                    (u0[0] + u1[0] + u2[0]) / 3.0,
                    (u0[1] + u1[1] + u2[1]) / 3.0,
                ];
                let w = weight_at(c_uv);
                if w > 1e-4 {
                    let s_eff = (1.0 + w * (z.shrinkage - 1.0)).clamp(0.5, 1.5);
                    if (s_eff - 1.0).abs() > 1e-5 {
                        let inv_s = 1.0 / s_eff;
                        for d in &mut tc.dm_inv {
                            *d *= inv_s;
                        }
                        tc.rest_area *= s_eff * s_eff;
                    }
                    if ti < self.tri_craft.len() {
                        self.tri_craft[ti].steam_relax = self.tri_craft[ti].steam_relax.max(w);
                    }
                    zone_hits += 1;
                }
            }

            for bc in &mut self.bend_constraints.items {
                if self.panel_ids[bc.v[0] as usize] != pid {
                    continue;
                }
                let u0 = self.uv[bc.v[0] as usize];
                let u1 = self.uv[bc.v[1] as usize];
                let mid = [0.5 * (u0[0] + u1[0]), 0.5 * (u0[1] + u1[1])];
                let w = weight_at(mid);
                if w > 1e-4 {
                    bc.rest_angle *= 1.0 - 0.85 * w;
                }
            }

            if zone_hits > 0 {
                self.steam_zones_applied += 1;
                total_affected += zone_hits;
            }
        }
        Ok(total_affected)
    }

    pub fn pin_vertex(&mut self, idx: usize) {
        if idx < self.inv_mass.len() {
            self.inv_mass[idx] = 0.0;
        }
    }

    /// Configure MD/Vellum closed-cavity internal air pressure & puffer volume zones.
    pub fn set_pressure_zones(&mut self, zones: Vec<PressureZoneSpec>) -> Result<(), SolverError> {
        for z in &zones {
            z.validate()
                .map_err(|e| SolverError::InvalidParam(e.to_string()))?;
        }
        // Reset previous pressure assignments
        for tc in &mut self.tri_craft {
            tc.pressure_pa = 0.0;
            tc.pressure_zone_id = -1;
        }
        for (zi, zone) in zones.iter().enumerate() {
            let pids: HashSet<u32> = zone
                .panel_ids
                .iter()
                .filter_map(|name| self.panel_name_to_id.get(name).copied())
                .collect();
            for (ti, &[a, _, _]) in self.triangles.iter().enumerate() {
                if ti < self.tri_craft.len() && pids.contains(&self.panel_ids[a as usize]) {
                    self.tri_craft[ti].pressure_pa = zone.pressure_pa;
                    self.tri_craft[ti].pressure_zone_id = zi as i32;
                }
            }
        }
        let rest_vols: Vec<f32> = (0..zones.len())
            .map(|zi| {
                compute_pressure_zone_volume(&self.pos, &self.triangles, &self.tri_craft, zi as i32)
            })
            .collect();
        self.pressure_zones = zones;
        self.pressure_zone_rest_volumes = rest_vols;
        Ok(())
    }

    /// Apply MD `Solidify` directly to a named panel at runtime, updating rest-shape snapshot
    /// and stiffening bending constraints across the panel.
    pub fn apply_solidify_panel(&mut self, panel_id: &str, strength: f32) -> usize {
        let Some(&pid) = self.panel_name_to_id.get(panel_id) else {
            return 0;
        };
        let s = strength.clamp(0.0, 1.0);
        self.solidify_rest_pos.clone_from(&self.pos);
        let mut count = 0usize;
        for (ti, &[a, _, _]) in self.triangles.iter().enumerate() {
            if self.panel_ids[a as usize] == pid && ti < self.tri_craft.len() {
                self.tri_craft[ti].solidify_strength = s;
                count += 1;
            }
        }
        let boost = 1.0 + 7.0 * s;
        for bc in &mut self.bend_constraints.items {
            if self.panel_ids[bc.v[0] as usize] == pid {
                bc.bend_stiff *= boost;
            }
        }
        count
    }

    /// Apply MD `Steam` iron relaxation in a UV disk (or full panel if `radius_m <= 0`).
    /// Relaxes plastic/creased bending `rest_angle` toward flat `0.0` by `relax_strength in [0, 1]`
    /// and optionally scales StVK rest matrix (`shrink_scale < 1.0` shrinks, `> 1.0` stretches).
    pub fn apply_steam_region(
        &mut self,
        panel_id: Option<&str>,
        center_uv: [f32; 2],
        radius_m: f32,
        relax_strength: f32,
        shrink_scale: f32,
    ) -> usize {
        let target_pid = panel_id.and_then(|name| self.panel_name_to_id.get(name).copied());
        let relax = relax_strength.clamp(0.0, 1.0);
        let r2 = if radius_m > 0.0 {
            radius_m * radius_m
        } else {
            f32::INFINITY
        };
        let inv_shrink = 1.0 / shrink_scale.clamp(0.6, 1.4);

        let in_region = |vi: usize| -> bool {
            if let Some(pid) = target_pid
                && self.panel_ids[vi] != pid
            {
                return false;
            }
            let du = self.uv[vi][0] - center_uv[0];
            let dv = self.uv[vi][1] - center_uv[1];
            du * du + dv * dv <= r2
        };

        let mut affected_bends = 0usize;
        for bc in &mut self.bend_constraints.items {
            let v0 = bc.v[0] as usize;
            let v1 = bc.v[1] as usize;
            if in_region(v0) || in_region(v1) {
                bc.rest_angle *= 1.0 - relax;
                affected_bends += 1;
            }
        }
        if (shrink_scale - 1.0).abs() > 1e-4 {
            for tc in &mut self.tri_constraints.items {
                if in_region(tc.v[0] as usize) {
                    for d in &mut tc.dm_inv {
                        *d *= inv_shrink;
                    }
                    tc.rest_area *= shrink_scale * shrink_scale;
                }
            }
        }
        for (ti, &[a, _, _]) in self.triangles.iter().enumerate() {
            if ti < self.tri_craft.len() && in_region(a as usize) {
                self.tri_craft[ti].steam_relax = relax;
            }
        }
        if affected_bends > 0 {
            self.steam_zones_applied += 1;
        }
        affected_bends
    }

    /// Stage-2 Vellum Drape: topologically weld seam pairs whose gap is within `tol_m`,
    /// and automatically synthesize cross-weld dihedral bending constraints (`Add Bend across Welds`).
    pub fn weld_seams_and_add_bend(&mut self, tol_m: f32, weld_bend_stiffness: f32) -> usize {
        if self.welded || self.weld_pairs.is_empty() {
            return 0;
        }
        let n = self.pos.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut welded_count = 0usize;
        for &(a, b) in &self.weld_pairs {
            let (ia, ib) = (a as usize, b as usize);
            if ia < n && ib < n && norm(sub(self.pos[ia], self.pos[ib])) <= tol_m {
                let ra = find(&mut parent, ia);
                let rb = find(&mut parent, ib);
                if ra != rb {
                    let mid = scale(add(self.pos[ra], self.pos[rb]), 0.5);
                    self.pos[ra] = mid;
                    self.pos[rb] = mid;
                    parent[rb] = ra;
                    welded_count += 1;
                }
            }
        }
        if welded_count == 0 {
            return 0;
        }
        for t in &mut self.triangles {
            t[0] = find(&mut parent, t[0] as usize) as u32;
            t[1] = find(&mut parent, t[1] as usize) as u32;
            t[2] = find(&mut parent, t[2] as usize) as u32;
        }
        for tc in &mut self.tri_constraints.items {
            tc.v[0] = find(&mut parent, tc.v[0] as usize) as u32;
            tc.v[1] = find(&mut parent, tc.v[1] as usize) as u32;
            tc.v[2] = find(&mut parent, tc.v[2] as usize) as u32;
        }
        let mut existing_edges: HashMap<(u32, u32), bool> = HashMap::new();
        for bc in &mut self.bend_constraints.items {
            bc.v[0] = find(&mut parent, bc.v[0] as usize) as u32;
            bc.v[1] = find(&mut parent, bc.v[1] as usize) as u32;
            bc.v[2] = find(&mut parent, bc.v[2] as usize) as u32;
            bc.v[3] = find(&mut parent, bc.v[3] as usize) as u32;
            let k = if bc.v[0] < bc.v[1] {
                (bc.v[0], bc.v[1])
            } else {
                (bc.v[1], bc.v[0])
            };
            existing_edges.insert(k, true);
        }
        let mut edge_adj: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for &[a, b, c] in &self.triangles {
            if a == b || b == c || c == a {
                continue;
            }
            for (e0, e1, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                let k = if e0 < e1 { (e0, e1) } else { (e1, e0) };
                edge_adj.entry(k).or_default().push(opp);
            }
        }
        let mut new_bends: Vec<BendConstraintPod> = self
            .bend_constraints
            .items
            .iter()
            .copied()
            .filter(|b| {
                b.v[0] != b.v[1]
                    && b.v[0] != b.v[2]
                    && b.v[0] != b.v[3]
                    && b.v[1] != b.v[2]
                    && b.v[1] != b.v[3]
                    && b.v[2] != b.v[3]
            })
            .collect();
        let mut added_bends = 0usize;
        for ((e0, e1), opps) in edge_adj {
            if opps.len() == 2
                && opps[0] != opps[1]
                && !existing_edges.contains_key(&(e0, e1))
            {
                let p0 = self.pos[e0 as usize];
                let p1 = self.pos[e1 as usize];
                new_bends.push(BendConstraintPod {
                    v: [e0, e1, opps[0], opps[1]],
                    rest_angle: 0.0,
                    bend_stiff: weld_bend_stiffness,
                    buckling_angle_rad: 0.45 * std::f32::consts::FRAC_PI_2,
                    buckling_stiffness: 0.30,
                    plastic_thresh_rad: std::f32::consts::PI,
                    plastic_rate: 0.0,
                    plastic_hardening: 0.0,
                    is_seam_fold: 1,
                    fold_strength: 100.0,
                    rest_edge_len: norm(sub(p1, p0)).max(1e-4),
                    _pad: [0.0; 2],
                });
                added_bends += 1;
            }
        }
        self.bend_constraints =
            color_constraints(new_bends, |c| vec![c.v[0], c.v[1], c.v[2], c.v[3]]);

        let valid_tris: Vec<TriStvkConstraintPod> = self
            .tri_constraints
            .items
            .iter()
            .copied()
            .filter(|c| c.v[0] != c.v[1] && c.v[1] != c.v[2] && c.v[2] != c.v[0])
            .collect();
        self.tri_constraints = color_constraints(valid_tris, |c| vec![c.v[0], c.v[1], c.v[2]]);

        let remapped_seams: Vec<SeamConstraintPod> = self
            .seam_constraints
            .items
            .iter()
            .copied()
            .map(|mut s| {
                s.v_a = find(&mut parent, s.v_a as usize) as u32;
                s.v_b = find(&mut parent, s.v_b as usize) as u32;
                s
            })
            .filter(|s| s.v_a != s.v_b)
            .collect();
        self.seam_constraints = color_constraints(remapped_seams, |c| vec![c.v_a, c.v_b]);

        for btn in &mut self.button_constraints {
            btn.v_button = find(&mut parent, btn.v_button as usize) as u32;
            btn.v_hole = find(&mut parent, btn.v_hole as usize) as u32;
        }
        for pt in &mut self.pin_tacks {
            pt.cloth_v = find(&mut parent, pt.cloth_v as usize) as u32;
        }
        self.unique_edges = extract_unique_edges(&self.triangles);
        self.welded = true;
        added_bends
    }

    /// Execute one frame (`params.dt`) using Vellum/CLO multi-threaded Rayon schedule:
    /// Substeps -> Parallel Graph-Colored Gauss-Seidel (StVK + Buckling Bend + Seam/Elastic/Zipper + Buttons + Attach + Pressure/Volume + Solidify)
    /// -> Parallel Jacobi Smoothing -> Parallel Body/Self Layer-Shock + Edge-Edge + Swept-CCD Collision
    /// -> Post-Collision & Polish Passes -> Multi-Pass Overstretch Untangling.
    pub fn step(&mut self, params: &SolverParamsPod) -> Result<DiagnosticsPod, SolverError> {
        if !params.dt.is_finite() || params.dt <= 0.0 || params.substeps == 0 {
            return Err(SolverError::InvalidParam(
                "dt must be > 0 and substeps >= 1".into(),
            ));
        }
        self.params = *params;
        if self.config_v3.paradigm == SolverParadigm::AvbdSchurPaa {
            return self.step_v3();
        }
        let t0 = Instant::now();
        let saved_pos = self.pos.clone();
        let saved_vel = self.vel.clone();

        let mut retries = 0u32;
        let max_passes = params.max_multipass.max(1);
        let mut diag = DiagnosticsPod::default();

        for attempt in 0..max_passes {
            if attempt > 0 {
                self.pos.clone_from(&saved_pos);
                self.vel.clone_from(&saved_vel);
                retries += 1;
            }
            let substeps = params.substeps * (1u32 << attempt.min(3));
            let h = params.dt / (substeps as f32);
            let mut local_params = *params;
            local_params.post_collision_passes = params.post_collision_passes + attempt * 2;

            let mut max_strain = 0.0_f32;
            let mut stress_sum = 0.0_f64;
            let mut stress_cnt = 0usize;
            let mut max_stress = 0.0_f32;
            let mut tight_cnt = 0usize;
            let mut max_pen_mm = 0.0_f32;
            let mut pen_verts = 0u32;
            let mut layer_inversions = 0u32;
            let mut overflow_cnt = 0u32;

            for _ in 0..substeps {
                let n = self.pos.len();
                let grav = if local_params.weld_stage == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    local_params.gravity
                };
                let damp = (1.0 - local_params.damping.clamp(0.0, 0.99)).max(0.01);

                // Predict positions (parallel via rayon)
                self.prev_pos.clone_from(&self.pos);
                self.pos
                    .par_iter_mut()
                    .zip(self.vel.par_iter_mut())
                    .zip(self.inv_mass.par_iter())
                    .for_each(|((p, v), &w)| {
                        if w > 0.0 {
                            v[0] = (v[0] + grav[0] * h) * damp;
                            v[1] = (v[1] + grav[1] * h) * damp;
                            v[2] = (v[2] + grav[2] * h) * damp;
                            p[0] += v[0] * h;
                            p[1] += v[1] * h;
                            p[2] += v[2] * h;
                        }
                    });

                // Apply closed-cavity Pressure & XPBD Volume inflation
                if !self.pressure_zones.is_empty() {
                    apply_pressure_and_volume_constraints(
                        &mut self.pos,
                        &mut self.vel,
                        &self.inv_mass,
                        &self.triangles,
                        &self.tri_craft,
                        &self.pressure_zones,
                        &self.pressure_zone_rest_volumes,
                        h,
                    );
                }

                // Parallel Conflict-Free Graph-Colored Gauss-Seidel passes
                for _ in 0..local_params.gs_iters.max(1) {
                    // 1. Orthotropic StVK membrane constraints (parallel per color batch)
                    for batch in &self.tri_constraints.batches {
                        let slice =
                            &self.tri_constraints.items[batch.start..batch.start + batch.count];
                        if batch.count >= PAR_BATCH_THRESHOLD {
                            let pos_ptr = SyncPosPtr::from_slice(&mut self.pos);
                            let inv_mass = &self.inv_mass;
                            let (b_strain, b_max_stress, b_sum, b_cnt, b_tight) = slice
                                .par_iter()
                                .map(|tc| {
                                    let i0 = tc.v[0] as usize;
                                    let i1 = tc.v[1] as usize;
                                    let i2 = tc.v[2] as usize;
                                    if i0 == i1 || i1 == i2 || i2 == i0 {
                                        return (0.0_f32, 0.0_f32, 0.0_f64, 0usize, 0usize);
                                    }
                                    // SAFETY: ColorBatch guarantees disjoint vertex indices across items.
                                    let (p0, p1, p2) = unsafe {
                                        (pos_ptr.read(i0), pos_ptr.read(i1), pos_ptr.read(i2))
                                    };
                                    let (dx0, dx1, dx2, es, skpa) = compute_tri_stvk_deltas(
                                        tc,
                                        p0,
                                        p1,
                                        p2,
                                        inv_mass[i0],
                                        inv_mass[i1],
                                        inv_mass[i2],
                                        h,
                                    );
                                    unsafe {
                                        pos_ptr.write(i0, add(p0, dx0));
                                        pos_ptr.write(i1, add(p1, dx1));
                                        pos_ptr.write(i2, add(p2, dx2));
                                    }
                                    (es, skpa, skpa as f64, 1usize, usize::from(es > 0.08))
                                })
                                .reduce(
                                    || (0.0_f32, 0.0_f32, 0.0_f64, 0usize, 0usize),
                                    |a, b| {
                                        (
                                            a.0.max(b.0),
                                            a.1.max(b.1),
                                            a.2 + b.2,
                                            a.3 + b.3,
                                            a.4 + b.4,
                                        )
                                    },
                                );
                            max_strain = max_strain.max(b_strain);
                            max_stress = max_stress.max(b_max_stress);
                            stress_sum += b_sum;
                            stress_cnt += b_cnt;
                            tight_cnt += b_tight;
                        } else {
                            for tc in slice {
                                let (es, skpa) =
                                    project_tri_stvk(tc, &mut self.pos, &self.inv_mass, h);
                                max_strain = max_strain.max(es);
                                max_stress = max_stress.max(skpa);
                                stress_sum += skpa as f64;
                                stress_cnt += 1;
                                if es > 0.08 {
                                    tight_cnt += 1;
                                }
                            }
                        }
                    }

                    // 2. Anisotropic bending + Buckling Dropoff + Plasticity (parallel per color batch)
                    let weld_stage = params.weld_stage;
                    for batch in &self.bend_constraints.batches {
                        let slice = &mut self.bend_constraints.items
                            [batch.start..batch.start + batch.count];
                        if batch.count >= PAR_BATCH_THRESHOLD {
                            let pos_ptr = SyncPosPtr::from_slice(&mut self.pos);
                            let inv_mass = &self.inv_mass;
                            slice.par_iter_mut().for_each(|bc| {
                                let [i0, i1, i2, i3] = [
                                    bc.v[0] as usize,
                                    bc.v[1] as usize,
                                    bc.v[2] as usize,
                                    bc.v[3] as usize,
                                ];
                                if i0 == i1
                                    || i0 == i2
                                    || i0 == i3
                                    || i1 == i2
                                    || i1 == i3
                                    || i2 == i3
                                {
                                    return;
                                }
                                // SAFETY: ColorBatch guarantees disjoint vertex indices across items.
                                let (p0, p1, p2, p3) = unsafe {
                                    (
                                        pos_ptr.read(i0),
                                        pos_ptr.read(i1),
                                        pos_ptr.read(i2),
                                        pos_ptr.read(i3),
                                    )
                                };
                                let deltas = if weld_stage == 0
                                    && bc.is_seam_fold == 1
                                    && bc.rest_angle.abs() > 1e-4
                                {
                                    let mut gated = avbd::active_bend_for_stage(bc, weld_stage);
                                    compute_bend_buckling_deltas(
                                        &mut gated,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        inv_mass[i0],
                                        inv_mass[i1],
                                        inv_mass[i2],
                                        inv_mass[i3],
                                        h,
                                    )
                                } else {
                                    compute_bend_buckling_deltas(
                                        bc,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        inv_mass[i0],
                                        inv_mass[i1],
                                        inv_mass[i2],
                                        inv_mass[i3],
                                        h,
                                    )
                                };
                                if let Some([d0, d1, d2, d3]) = deltas {
                                    unsafe {
                                        pos_ptr.write(i0, add(p0, d0));
                                        pos_ptr.write(i1, add(p1, d1));
                                        pos_ptr.write(i2, add(p2, d2));
                                        pos_ptr.write(i3, add(p3, d3));
                                    }
                                }
                            });
                        } else {
                            for bc in slice {
                                if weld_stage == 0
                                    && bc.is_seam_fold == 1
                                    && bc.rest_angle.abs() > 1e-4
                                {
                                    let mut gated = avbd::active_bend_for_stage(bc, weld_stage);
                                    project_bend_buckling(&mut gated, &mut self.pos, &self.inv_mass, h);
                                } else {
                                    project_bend_buckling(bc, &mut self.pos, &self.inv_mass, h);
                                }
                            }
                        }
                    }

                    // 3. Seams, Elastics, Seam Taping, Zippers, Puckering (parallel per color batch)
                    for batch in &self.seam_constraints.batches {
                        let slice =
                            &self.seam_constraints.items[batch.start..batch.start + batch.count];
                        let welded = self.welded;
                        if batch.count >= PAR_BATCH_THRESHOLD {
                            let pos_ptr = SyncPosPtr::from_slice(&mut self.pos);
                            let inv_mass = &self.inv_mass;
                            slice.par_iter().for_each(|sc| {
                                if welded
                                    && sc.weld_ready == 1
                                    && sc.is_elastic == 0
                                    && sc.is_taped == 0
                                {
                                    return;
                                }
                                let ia = sc.v_a as usize;
                                let ib = sc.v_b as usize;
                                if ia == ib {
                                    return;
                                }
                                // SAFETY: ColorBatch guarantees disjoint vertex indices across items.
                                let (pa, pb) = unsafe { (pos_ptr.read(ia), pos_ptr.read(ib)) };
                                if let Some((da, db)) = compute_seam_deltas(
                                    sc,
                                    pa,
                                    pb,
                                    inv_mass[ia],
                                    inv_mass[ib],
                                    h,
                                ) {
                                    unsafe {
                                        pos_ptr.write(ia, add(pa, da));
                                        pos_ptr.write(ib, add(pb, db));
                                    }
                                }
                            });
                        } else {
                            for sc in slice {
                                if welded
                                    && sc.weld_ready == 1
                                    && sc.is_elastic == 0
                                    && sc.is_taped == 0
                                {
                                    continue;
                                }
                                project_seam(sc, &mut self.pos, &self.inv_mass, h);
                            }
                        }
                    }

                    // 4. Physical Button closures
                    for btn in &self.button_constraints {
                        project_button(btn, &mut self.pos, &self.inv_mass, h);
                    }

                    // 5. Barycentric Sliding Attach
                    for ac in &mut self.attach_constraints {
                        project_attach(
                            ac,
                            &mut self.pos,
                            &self.inv_mass,
                            &self.body_verts,
                            &self.body_tris,
                        );
                    }

                    // 5b. MD Pin & Panel-to-Avatar Tack constraints
                    for pt in &self.pin_tacks {
                        project_pin_tack(
                            pt.cloth_v as usize,
                            pt.target,
                            pt.rest_len_m,
                            pt.stiffness,
                            &mut self.pos,
                            &self.inv_mass,
                            h,
                        );
                    }

                    // 6. MD Solidify sculptural shape & angle retention
                    apply_solidify_shape_retention(
                        &mut self.pos,
                        &self.solidify_rest_pos,
                        &self.inv_mass,
                        &self.triangles,
                        &self.tri_craft,
                        &self.panel_ids,
                    );
                    apply_solidify_angle_retention(
                        &mut self.bend_constraints.items,
                        &self.pos,
                        &self.panel_ids,
                        &self.panel_solidify_angle_strength,
                    );
                }

                // Parallel Jacobi smoothing pass (blended correction for high-frequency stability)
                for _ in 0..local_params.jacobi_iters {
                    let snap = self.pos.clone();
                    let inv_mass = &self.inv_mass;
                    let tri_deltas: Vec<([usize; 3], [[f32; 3]; 3])> = self
                        .tri_constraints
                        .items
                        .par_iter()
                        .map(|tc| {
                            let i0 = tc.v[0] as usize;
                            let i1 = tc.v[1] as usize;
                            let i2 = tc.v[2] as usize;
                            if i0 == i1 || i1 == i2 || i2 == i0 {
                                return ([i0, i1, i2], [[0.0; 3]; 3]);
                            }
                            let (dx0, dx1, dx2, _, _) = compute_tri_stvk_deltas(
                                tc,
                                snap[i0],
                                snap[i1],
                                snap[i2],
                                inv_mass[i0],
                                inv_mass[i1],
                                inv_mass[i2],
                                h,
                            );
                            ([i0, i1, i2], [dx0, dx1, dx2])
                        })
                        .collect();

                    let mut acc = vec![[0.0_f32; 3]; n];
                    let mut cnt = vec![0u32; n];
                    for (ids, ds) in tri_deltas {
                        for k in 0..3 {
                            let vi = ids[k];
                            acc[vi] = add(acc[vi], ds[k]);
                            cnt[vi] += 1;
                        }
                    }
                    self.pos
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(i, p)| {
                            if inv_mass[i] > 0.0 && cnt[i] > 0 {
                                let avg_dx = scale(acc[i], 0.5 / cnt[i] as f32);
                                *p = add(snap[i], avg_dx);
                            }
                        });
                }

                // Post-Collision Passes (`stacked layers + 2`) with Parallel Swept-CCD + Layer Shock + Edge-Edge
                for _ in 0..local_params.post_collision_passes.max(1) {
                    let (b_pen, b_cnt, b_ovf) = resolve_body_collisions(
                        &mut self.pos,
                        &self.prev_pos,
                        &self.inv_mass,
                        &self.coll_radius,
                        &self.body_verts,
                        &self.body_tris,
                        &self.body_bvh,
                        &local_params,
                    );
                    max_pen_mm = b_pen;
                    pen_verts = b_cnt;
                    overflow_cnt += b_ovf;

                    let (inv_l, s_ovf) = resolve_self_collisions_layer_shock(
                        &mut self.pos,
                        &self.prev_pos,
                        &self.inv_mass,
                        &self.vertex_deactivated,
                        &self.coll_radius,
                        &self.layers,
                        &self.triangles,
                        &self.unique_edges,
                        &local_params,
                    );
                    layer_inversions = inv_l;
                    overflow_cnt += s_ovf;
                }

                // Polish passes: re-enforce seam/elastic/button/attach/pin-tack after collision resolution
                for _ in 0..local_params.polish_passes {
                    for sc in &self.seam_constraints.items {
                        if self.welded
                            && sc.weld_ready == 1
                            && sc.is_elastic == 0
                            && sc.is_taped == 0
                        {
                            continue;
                        }
                        project_seam(sc, &mut self.pos, &self.inv_mass, h);
                    }
                    for btn in &self.button_constraints {
                        project_button(btn, &mut self.pos, &self.inv_mass, h);
                    }
                    for ac in &mut self.attach_constraints {
                        project_attach(
                            ac,
                            &mut self.pos,
                            &self.inv_mass,
                            &self.body_verts,
                            &self.body_tris,
                        );
                    }
                    for pt in &self.pin_tacks {
                        project_pin_tack(
                            pt.cloth_v as usize,
                            pt.target,
                            pt.rest_len_m,
                            pt.stiffness,
                            &mut self.pos,
                            &self.inv_mass,
                            h,
                        );
                    }
                }

                // Update velocities (parallel via rayon)
                let inv_h = 1.0 / h;
                self.vel
                    .par_iter_mut()
                    .zip(self.pos.par_iter())
                    .zip(self.prev_pos.par_iter())
                    .zip(self.inv_mass.par_iter())
                    .for_each(|(((v, p), prev), &w)| {
                        if w > 0.0 {
                            v[0] = (p[0] - prev[0]) * inv_h;
                            v[1] = (p[1] - prev[1]) * inv_h;
                            v[2] = (p[2] - prev[2]) * inv_h;
                        } else {
                            *v = [0.0; 3];
                        }
                    });
            }

            // Compute max seam gap
            let max_seam_gap_m: f32 = self
                .seam_constraints
                .items
                .par_iter()
                .filter(|sc| sc.is_elastic == 0 && sc.is_taped == 0)
                .map(|sc| {
                    (norm(sub(self.pos[sc.v_a as usize], self.pos[sc.v_b as usize])) - sc.rest_len)
                        .abs()
                })
                .reduce(|| 0.0_f32, f32::max);

            diag = DiagnosticsPod {
                max_penetration_mm: max_pen_mm,
                penetrating_verts: pen_verts,
                max_seam_gap_mm: max_seam_gap_m * 1000.0,
                layer_inversions,
                max_strain_pct: max_strain * 100.0,
                mean_stress_kpa: if stress_cnt > 0 {
                    (stress_sum / stress_cnt as f64) as f32
                } else {
                    0.0
                },
                max_stress_kpa: max_stress,
                fit_tight_ratio: if stress_cnt > 0 {
                    tight_cnt as f32 / stress_cnt as f32
                } else {
                    0.0
                },
                contact_overflow_count: overflow_cnt,
                multipass_retries: retries,
                solve_time_ms: t0.elapsed().as_secs_f32() * 1000.0,
                active_backend: match self.backend {
                    ComputeBackendKind::CpuRayon => 0,
                    ComputeBackendKind::Cuda => 1,
                },
                self_intersections: layer_inversions,
                _pad: [0; 3],
            };

            if 1.0 + max_strain <= params.overstretch_limit || attempt + 1 == max_passes {
                break;
            }
        }

        self.diagnostics = diag;
        Ok(diag)
    }

    /// Validate and set the v0.3.0 solver configuration (`SolverConfigV3`).
    pub fn set_config_v3(&mut self, cfg: SolverConfigV3) -> Result<(), SolverError> {
        cfg.validate()
            .map_err(|e| SolverError::InvalidParam(e.to_string()))?;
        self.config_v3 = cfg;
        Ok(())
    }

    /// Inspect the active v0.3.0 solver configuration (`SolverConfigV3`).
    pub fn config_v3(&self) -> &SolverConfigV3 {
        &self.config_v3
    }

    /// Execute one frame (`self.params.dt`) using the 2026–2027 `AvbdSchurPaa` solver core
    /// with the selected `ContactBarrierMode` and `StrainLimitModel`, updating `self.diagnostics`.
    pub fn step_v3(&mut self) -> Result<DiagnosticsPod, SolverError> {
        let active_backend = match self.backend {
            ComputeBackendKind::CpuRayon => 0,
            ComputeBackendKind::Cuda => 1,
        };
        let diag = avbd::step_avbd_schur_paa(
            &mut self.pos,
            &mut self.prev_pos,
            &mut self.vel,
            &self.inv_mass,
            &self.vertex_deactivated,
            &self.coll_radius,
            &self.uv,
            &self.panel_ids,
            &self.layers,
            &self.triangles,
            &self.tri_craft,
            &self.solidify_rest_pos,
            &self.panel_solidify_angle_strength,
            &self.tri_constraints.items,
            &mut self.bend_constraints.items,
            &self.seam_constraints.items,
            &self.button_constraints,
            &mut self.attach_constraints,
            &self.pin_tacks,
            &self.pressure_zones,
            &self.pressure_zone_rest_volumes,
            self.welded,
            &self.body_verts,
            &self.body_tris,
            &self.body_bvh,
            &self.params,
            &self.config_v3,
            &mut self.avbd_state,
            active_backend,
        )?;
        self.diagnostics = diag;
        Ok(diag)
    }

    /// Multi-layer ordered draping using the v0.3.0 `AvbdSchurPaa` solver.
    /// When multiple garment layers are present, drapes progressively from inner to outer layers
    /// while holding unactivated outer layers fixed, then settles all layers together.
    pub fn step_drape_v3(&mut self, frames: usize) -> Result<DiagnosticsPod, SolverError> {
        if frames == 0 {
            return Ok(self.diagnostics);
        }
        let mut unique_layers: Vec<i32> = self.layers.clone();
        unique_layers.sort_unstable();
        unique_layers.dedup();

        if unique_layers.len() <= 1 {
            let mut last = self.diagnostics;
            for _ in 0..frames {
                last = self.step_v3()?;
            }
            return Ok(last);
        }

        let orig_inv_mass = self.inv_mass.clone();
        let n_layers = unique_layers.len();
        // Allocate roughly half of frames across progressive layer unlock and half to joint settling
        let stage_frames = ((frames / 2) / n_layers).max(1);
        let mut frames_done = 0usize;
        let mut last = self.diagnostics;

        for &max_layer in &unique_layers {
            for (i, &layer) in self.layers.iter().enumerate() {
                if layer > max_layer {
                    self.inv_mass[i] = 0.0;
                    self.vel[i] = [0.0; 3];
                } else {
                    self.inv_mass[i] = orig_inv_mass[i];
                }
            }
            let steps_this_stage = stage_frames.min(frames.saturating_sub(frames_done));
            for _ in 0..steps_this_stage {
                last = self.step_v3()?;
                frames_done += 1;
            }
            if frames_done >= frames {
                break;
            }
        }

        // Restore full mass mask and finish remaining joint-drape frames
        self.inv_mass.copy_from_slice(&orig_inv_mass);
        while frames_done < frames {
            last = self.step_v3()?;
            frames_done += 1;
        }
        Ok(last)
    }

    /// Compute implicit-adjoint parameter sensitivities of
    /// `L(x) = 0.5 * sum_i w_i * ||x_i - x_i^target||^2` at the current equilibrium state.
    pub fn compute_adjoint_sensitivity(
        &self,
        target_positions: &[[f32; 3]],
        vertex_weights: &[f32],
    ) -> Result<AdjointSensitivityReport, SolverError> {
        if target_positions.len() != self.pos.len() {
            return Err(SolverError::InvalidParam(format!(
                "target_positions length {} does not match vertex count {}",
                target_positions.len(),
                self.pos.len()
            )));
        }
        if !vertex_weights.is_empty() && vertex_weights.len() != self.pos.len() {
            return Err(SolverError::InvalidParam(format!(
                "vertex_weights length {} does not match vertex count {}",
                vertex_weights.len(),
                self.pos.len()
            )));
        }
        Ok(adjoint::compute_adjoint_sensitivity(
            self,
            target_positions,
            vertex_weights,
            512,
            1e-8,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{MeshMode, NamedEdge, PanelSpecV2, TrimSpec};
    use garment_mesh::mesh_panel;
    use kernels_cpu::{effective_bend_stiffness, eval_tri_stvk_forces};

    fn square_panel(
        id: &str,
        size: f32,
        pd_mm: f32,
        layer: i32,
        z: f32,
        fabric: &str,
    ) -> PanelMesh {
        let spec = PanelSpecV2 {
            id: id.into(),
            fabric: fabric.into(),
            layer,
            grain_deg: 0.0,
            particle_distance_mm: pd_mm,
            mesh_mode: MeshMode::QuadAligned,
            outer_loop: vec![[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]],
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
        };
        let mut m = mesh_panel(&spec).unwrap();
        for p in &mut m.pos_3d {
            p[2] = z;
        }
        m
    }

    #[test]
    fn analytical_orthotropic_stvk_warp_weft_bias_moduli_and_so3_invariance() {
        let mut fab = FabricPhysicsV2::preset("cotton_poplin").unwrap();
        fab.stretch_warp = 4000.0;
        fab.stretch_weft = 1000.0;
        fab.shear = 600.0;
        fab.poisson_ratio = 0.25;

        let uv = vec![[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let t0 = build_tri_stvk_pod([0, 1, 2], 0, &uv, &fab, 1.0, 1.0, 1.0).unwrap();
        let t1 = build_tri_stvk_pod([0, 2, 3], 0, &uv, &fab, 1.0, 1.0, 1.0).unwrap();

        let ang = 0.73_f32;
        let (sa, ca) = ang.sin_cos();
        let k = [1.0_f32 / 3.0_f32.sqrt(); 3];
        let rodrigues = |p: [f32; 3]| -> [f32; 3] {
            let kv = math::cross(k, p);
            let kdotp = math::dot(k, p);
            [
                p[0] * ca + kv[0] * sa + k[0] * kdotp * (1.0 - ca) + 5.0,
                p[1] * ca + kv[1] * sa + k[1] * kdotp * (1.0 - ca) - 2.0,
                p[2] * ca + kv[2] * sa + k[2] * kdotp * (1.0 - ca) + 1.1,
            ]
        };
        let rpos: Vec<[f32; 3]> = uv.iter().map(|&[u, v]| rodrigues([u, v, 0.0])).collect();
        let f_rot = eval_tri_stvk_forces(&t0, &rpos);
        for fv in f_rot {
            let rel_err = norm(fv) / fab.stretch_warp;
            assert!(
                rel_err < 1e-6,
                "SO(3) invariance violated: residual force = {} (relative = {})",
                norm(fv),
                rel_err
            );
        }

        let eps = 0.005_f32;
        let pos_warp = vec![
            [0.0, 0.0, 0.0],
            [1.0 + eps, 0.0, 0.0],
            [1.0 + eps, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let fw0 = eval_tri_stvk_forces(&t0, &pos_warp);
        let fw1 = eval_tri_stvk_forces(&t1, &pos_warp);
        let rx_warp = -(fw0[1][0] + fw0[2][0] + fw1[1][0]);

        let pos_weft = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0 + eps, 0.0],
            [0.0, 1.0 + eps, 0.0],
        ];
        let fy0 = eval_tri_stvk_forces(&t0, &pos_weft);
        let fy1 = eval_tri_stvk_forces(&t1, &pos_weft);
        let ry_weft = -(fy0[2][1] + fy1[1][1] + fy1[2][1]);

        let ratio = rx_warp / ry_weft;
        let expected_ratio = fab.stretch_warp / fab.stretch_weft;
        assert!(
            ((ratio - expected_ratio) / expected_ratio).abs() < 0.01,
            "warp/weft ratio {ratio} deviated from analytical {expected_ratio}"
        );

        let gamma = 0.005_f32;
        let pos_shear = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0 + gamma, 1.0, 0.0],
            [gamma, 1.0, 0.0],
        ];
        let fs0 = eval_tri_stvk_forces(&t0, &pos_shear);
        let fs1 = eval_tri_stvk_forces(&t1, &pos_shear);
        let rx_shear = -(fs0[2][0] + fs1[1][0] + fs1[2][0]);
        let g_eff = rx_shear / gamma;
        assert!(
            ((g_eff - fab.shear) / fab.shear).abs() < 0.02,
            "shear modulus {g_eff} deviated from analytical {}",
            fab.shear
        );
    }

    #[test]
    fn buckling_threshold_and_plasticity_retention() {
        let mut b = BendConstraintPod {
            v: [0, 1, 2, 3],
            rest_angle: 0.0,
            bend_stiff: 0.05,
            buckling_angle_rad: 30.0_f32.to_radians(),
            buckling_stiffness: 0.20,
            plastic_thresh_rad: 25.0_f32.to_radians(),
            plastic_rate: 0.5,
            plastic_hardening: 0.1,
            is_seam_fold: 0,
            fold_strength: 0.0,
            rest_edge_len: 0.1,
            _pad: [0.0; 2],
        };
        let k_pre = effective_bend_stiffness(&b, 20.0_f32.to_radians());
        let k_post = effective_bend_stiffness(&b, 45.0_f32.to_radians());
        assert!((k_pre - 0.05).abs() < 1e-6);
        assert!((k_post / k_pre - 0.20).abs() < 1e-6);

        let theta = 60.0_f32.to_radians();
        let mut pos = vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [-0.1, 0.05, 0.0],
            [0.1 * theta.cos(), 0.05, 0.1 * theta.sin()],
        ];
        let inv_mass = vec![0.0, 0.0, 0.0, 1.0];
        project_bend_buckling(&mut b, &mut pos, &inv_mass, 1.0 / 60.0);
        assert!(
            b.rest_angle.abs() > 10.0_f32.to_radians(),
            "expected permanent plastic crease shift, got rest_angle={}",
            b.rest_angle.to_degrees()
        );
    }

    #[test]
    fn three_layer_shock_zero_layer_inversion_and_inflate_collision_recovery() {
        let mut p0 = square_panel("inner", 0.16, 40.0, 0, 0.0, "cotton_poplin");
        let mut p1 = square_panel("mid", 0.16, 40.0, 1, 0.0, "cotton_poplin");
        let mut p2 = square_panel("outer", 0.16, 40.0, 2, 0.0, "cotton_poplin");
        for (panel, y_val) in [(&mut p0, 0.000_f32), (&mut p1, 0.004), (&mut p2, 0.008)] {
            for (i, &[u, v]) in panel.uv.iter().enumerate() {
                panel.pos_3d[i] = [v, y_val, u];
            }
        }
        let n0 = p0.pos_3d.len();
        let n1 = p1.pos_3d.len();
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver =
            GarmentSolver::from_panels(&[p0, p1, p2], &fabs, CompiledSeams::default()).unwrap();

        for i in 0..n0 {
            solver.pin_vertex(i);
        }
        for i in (n0 + n1)..solver.vel.len() {
            solver.vel[i] = [0.0, -1.5, 0.0];
        }

        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 8,
            post_collision_passes: 5,
            layer_shock: 6.0,
            enable_self_collision: 1,
            enable_body_collision: 0,
            ..Default::default()
        };
        let mut last_diag = DiagnosticsPod::default();
        for _ in 0..5 {
            last_diag = solver.step(&params).unwrap();
        }
        assert_eq!(
            last_diag.layer_inversions, 0,
            "Layer Shock must prevent layer inversions"
        );
        let mean_y = |range: std::ops::Range<usize>| -> f32 {
            solver.pos[range.clone()].iter().map(|p| p[1]).sum::<f32>() / range.len() as f32
        };
        assert!(mean_y(0..n0) < mean_y(n0..n0 + n1));
        assert!(mean_y(n0..n0 + n1) < mean_y(n0 + n1..solver.pos.len()));

        let mut p_pen = square_panel("patch", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        for (i, &[u, v]) in p_pen.uv.iter().enumerate() {
            p_pen.pos_3d[i] = [u, -0.005, v];
        }
        let mut body_solver =
            GarmentSolver::from_panels(&[p_pen], &fabs, CompiledSeams::default()).unwrap();
        let body_verts = vec![
            [-0.2, 0.0, -0.2],
            [-0.2, 0.0, 0.4],
            [0.4, 0.0, 0.4],
            [0.4, 0.0, -0.2],
        ];
        let body_tris = vec![[0, 1, 2], [0, 2, 3]];
        body_solver.set_body_collider(body_verts, body_tris);

        for frame in 0..10 {
            let p_inf = SolverParamsPod {
                dt: 1.0 / 60.0,
                substeps: 6,
                post_collision_passes: 4,
                deflate_offset_m: 0.008,
                inflate_progress: (frame + 1) as f32 / 10.0,
                gravity: [0.0, 0.0, 0.0],
                enable_body_collision: 1,
                enable_self_collision: 0,
                ..Default::default()
            };
            last_diag = body_solver.step(&p_inf).unwrap();
        }
        assert_eq!(
            last_diag.penetrating_verts, 0,
            "Inflate Collisions must recover 5mm penetration"
        );
        for p in &body_solver.pos {
            assert!(p[1] >= 0.0, "vertex still below body surface: y={}", p[1]);
        }
    }

    #[test]
    fn sliding_attach_glides_tangentially_and_pins_normally() {
        let mut p = square_panel("band", 0.10, 50.0, 0, 0.0, "cotton_poplin");
        for (i, &[u, v]) in p.uv.iter().enumerate() {
            p.pos_3d[i] = [u, 0.003, v];
        }
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&[p], &fabs, CompiledSeams::default()).unwrap();
        let body_verts = vec![
            [-0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.0, -0.5],
        ];
        let body_tris = vec![[0, 1, 2], [0, 2, 3]];
        solver.set_body_collider(body_verts, body_tris);

        solver.attach_constraints.push(AttachConstraintPod {
            cloth_v: 0,
            body_tri: 0,
            bary: [0.33, 0.33, 0.34],
            sliding_rate: 1.0,
            velocity_blend: 0.0,
            stiffness: 1.0,
            offset_m: 0.002,
            _pad: [0.0; 3],
        });
        let x_before = solver.pos[0][0];
        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 4,
            gravity: [5.0, 0.0, 0.0],
            enable_self_collision: 0,
            enable_body_collision: 0,
            ..Default::default()
        };
        for _ in 0..8 {
            solver.step(&params).unwrap();
        }
        assert!(
            solver.pos[0][0] > x_before + 0.01,
            "sliding attach should glide tangentially under +X force"
        );
        assert!(
            (solver.pos[0][1] - 0.002).abs() < 0.0005,
            "sliding attach must hold normal offset within 0.5mm, got {}",
            solver.pos[0][1]
        );
    }

    #[test]
    fn contact_buffer_overflow_explicitly_reported_never_silent() {
        let mut p = square_panel("patch", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        for (i, &[u, v]) in p.uv.iter().enumerate() {
            p.pos_3d[i] = [u, 0.0005, v];
        }
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&[p], &fabs, CompiledSeams::default()).unwrap();
        let body_verts = vec![[-0.2, 0.0, -0.2], [-0.2, 0.0, 0.4], [0.4, 0.0, 0.4]];
        let body_tris = vec![[0, 1, 2]; 8];
        solver.set_body_collider(body_verts, body_tris);

        let params = SolverParamsPod {
            max_contacts_per_vert: 2,
            enable_body_collision: 1,
            enable_self_collision: 0,
            substeps: 1,
            ..Default::default()
        };
        let diag = solver.step(&params).unwrap();
        assert!(
            diag.contact_overflow_count > 0,
            "contact buffer saturation must be reported explicitly, never silently dropped"
        );
    }

    #[test]
    fn two_stage_weld_adds_cross_seam_bends_and_multipass_triggers_on_overstretch() {
        let p_left = square_panel("left", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        let mut p_right = square_panel("right", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        for p in &mut p_right.pos_3d {
            p[0] += 0.135;
        }
        let seams = vec![garment_ir::SeamSpecV2 {
            id: "center_seam".into(),
            side_m: vec![garment_ir::EdgeRef {
                panel: "left".into(),
                edge: "right".into(),
                t0: 0.0,
                t1: 1.0,
                ..Default::default()
            }],
            side_n: vec![garment_ir::EdgeRef {
                panel: "right".into(),
                edge: "left".into(),
                t0: 0.0,
                t1: 1.0,
                ..Default::default()
            }],
            reverse: garment_ir::ReverseMode::Reversed,
            anchors: vec![],
            seam_type: garment_ir::SeamType::Flat,
            fold_angle_deg: 180.0,
            fold_strength: 0.0,
            tension: None,
            sublayer: garment_ir::SublayerOrder::Auto,
            tape: None,
            weld: true,
            add_bend_across_weld: true,
            compliance: 1e-6,
            ..Default::default()
        }];
        let panels = vec![p_left, p_right];
        let mut panel_vertex_offsets = HashMap::new();
        let mut panel_meshes = HashMap::new();
        let mut acc = 0u32;
        for pm in &panels {
            panel_vertex_offsets.insert(pm.panel_id.clone(), acc);
            acc += pm.uv.len() as u32;
            panel_meshes.insert(pm.panel_id.clone(), pm.clone());
        }
        let offsets = garment_seam::GarmentPanelOffsets {
            panel_vertex_offsets,
            panel_meshes,
        };
        let compiled = garment_seam::compile_seams_and_elastics(&seams, &[], &offsets).unwrap();
        assert!(!compiled.seam_constraints.is_empty());

        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&panels, &fabs, compiled).unwrap();

        let stage1 = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 6,
            gs_iters: 6,
            weld_stage: 0,
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };
        let mut d1 = DiagnosticsPod::default();
        for _ in 0..10 {
            d1 = solver.step(&stage1).unwrap();
        }
        assert!(
            d1.max_seam_gap_mm < 1.0,
            "stage-1 stitch closure gap should drop < 1mm, got {}mm",
            d1.max_seam_gap_mm
        );

        let bends_before = solver.bend_constraints.items.len();
        let added = solver.weld_seams_and_add_bend(0.005, 0.02);
        assert!(
            added > 0,
            "expected cross-seam bending constraints to be added upon welding"
        );
        assert_eq!(solver.bend_constraints.items.len(), bends_before + added);
        assert!(solver.welded);

        let last_v = solver.pos.len() - 1;
        solver.pos[last_v][0] += 0.08;
        let stage2 = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 4,
            gs_iters: 4,
            weld_stage: 1,
            overstretch_limit: 1.02,
            max_multipass: 2,
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };
        let d2 = solver.step(&stage2).unwrap();
        assert!(
            d2.multipass_retries >= 1,
            "expected multi-pass untangling retry when strain exceeds overstretch_limit"
        );
    }

    #[test]
    fn parallel_rayon_matches_single_thread_deterministically() {
        // Large enough panel (>= 64 constraints per color batch) to engage parallel Gauss-Seidel
        let p = square_panel("big", 0.50, 25.0, 0, 0.0, "cotton_poplin");
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 4,
            gs_iters: 3,
            jacobi_iters: 1,
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };

        let mut s1 = GarmentSolver::from_panels(std::slice::from_ref(&p), &fabs, CompiledSeams::default()).unwrap();
        s1.pin_vertex(0);
        s1.pin_vertex(1);
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool1.install(|| {
            for _ in 0..3 {
                s1.step(&params).unwrap();
            }
        });

        let mut s4 = GarmentSolver::from_panels(&[p], &fabs, CompiledSeams::default()).unwrap();
        s4.pin_vertex(0);
        s4.pin_vertex(1);
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        pool4.install(|| {
            for _ in 0..3 {
                s4.step(&params).unwrap();
            }
        });

        let max_diff = s1
            .pos
            .iter()
            .zip(s4.pos.iter())
            .map(|(&a, &b)| norm(sub(a, b)))
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "1-thread vs 4-thread parallel Gauss-Seidel diverged by {max_diff} m"
        );
    }

    #[test]
    fn swept_ccd_prevents_fast_cloth_tunneling_through_body() {
        let mut p = square_panel("fast_sheet", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        for (i, &[u, v]) in p.uv.iter().enumerate() {
            p.pos_3d[i] = [u, 0.015, v]; // 15mm above body plane y=0
        }
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&[p], &fabs, CompiledSeams::default()).unwrap();
        let body_verts = vec![
            [-0.2, 0.0, -0.2],
            [-0.2, 0.0, 0.4],
            [0.4, 0.0, 0.4],
            [0.4, 0.0, -0.2],
        ];
        let body_tris = vec![[0, 1, 2], [0, 2, 3]];
        solver.set_body_collider(body_verts, body_tris);

        // Give cloth huge downward velocity (-6 m/s => 10 cm/frame, way past plane in 1 substep)
        solver.vel.fill([0.0, -6.0, 0.0]);
        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 1,
            post_collision_passes: 2,
            enable_body_collision: 1,
            enable_self_collision: 0,
            ..Default::default()
        };
        let _ = solver.step(&params).unwrap();
        for pt in &solver.pos {
            assert!(
                pt[1] >= 0.0,
                "Swept-AABB CCD failed: fast vertex tunneled to y={}",
                pt[1]
            );
        }
    }

    #[test]
    fn solidify_retains_shape_and_steam_relaxes_creases() {
        let mut p = square_panel("collar", 0.16, 40.0, 0, 0.0, "cotton_poplin");
        for (i, &[u, v]) in p.uv.iter().enumerate() {
            p.pos_3d[i] = [u, v, 0.0];
        }
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&[p], &fabs, CompiledSeams::default()).unwrap();
        // Pre-crease all interior bends to 45 deg
        for bc in &mut solver.bend_constraints.items {
            bc.rest_angle = 45.0_f32.to_radians();
        }
        let n_solid = solver.apply_solidify_panel("collar", 0.9);
        assert!(n_solid > 0);
        let max_angle_before = solver
            .bend_constraints
            .items
            .iter()
            .map(|b| b.rest_angle.abs())
            .fold(0.0_f32, f32::max);
        assert!(max_angle_before > 40.0_f32.to_radians());

        // Steam iron across entire collar relaxes creases by 80%
        let steamed = solver.apply_steam_region(Some("collar"), [0.08, 0.08], 0.25, 0.8, 1.0);
        assert!(steamed > 0);
        let max_angle_after = solver
            .bend_constraints
            .items
            .iter()
            .map(|b| b.rest_angle.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_angle_after < max_angle_before * 0.25,
            "Steam should relax crease rest angles, got {} deg",
            max_angle_after.to_degrees()
        );
    }

    #[test]
    fn trims_button_piping_and_cavity_pressure_inflate() {
        let p_a = square_panel("front_l", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        let mut p_b = square_panel("front_r", 0.12, 40.0, 0, 0.0, "cotton_poplin");
        for pt in &mut p_b.pos_3d {
            pt[0] += 0.15; // 3 cm apart
        }
        let panels = vec![p_a, p_b];
        let mut panel_vertex_offsets = HashMap::new();
        let mut panel_meshes = HashMap::new();
        let mut acc = 0u32;
        for pm in &panels {
            panel_vertex_offsets.insert(pm.panel_id.clone(), acc);
            acc += pm.uv.len() as u32;
            panel_meshes.insert(pm.panel_id.clone(), pm.clone());
        }
        let offsets = garment_seam::GarmentPanelOffsets {
            panel_vertex_offsets,
            panel_meshes,
        };
        let trims = vec![
            TrimSpec::Piping {
                id: "hem_piping".into(),
                panel: "front_l".into(),
                edge_or_line: "bottom".into(),
                t0: 0.0,
                t1: 1.0,
                radius_mm: 4.0,
                bend_stiffness: 0.1,
                density_g_per_m: 15.0,
            },
            TrimSpec::ButtonPair {
                id: "btn1".into(),
                button_panel: "front_l".into(),
                button_uv: [0.12, 0.06],
                hole_panel: "front_r".into(),
                hole_uv: [0.0, 0.06],
                radius_mm: 6.0,
                stiffness: 5000.0,
                engaged: true,
            },
        ];
        let compiled =
            garment_seam::compile_seams_elastics_and_trims(&[], &[], &trims, &offsets).unwrap();
        assert_eq!(compiled.button_constraints.len(), 1);
        assert!(!compiled.piping_radius_overrides.is_empty());

        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let mut solver = GarmentSolver::from_panels(&panels, &fabs, compiled).unwrap();
        // Verify piping increased collision radius to >= 4 mm
        let max_r = solver.coll_radius.iter().copied().fold(0.0_f32, f32::max);
        assert!(max_r >= 0.0039, "expected piping radius >= 4mm, got {max_r}");

        // Configure outward pressure on front_l (+150 Pa pushes +Z normal)
        solver
            .set_pressure_zones(vec![PressureZoneSpec {
                id: "puffer".into(),
                panel_ids: vec!["front_l".into()],
                pressure_pa: 150.0,
                rest_volume_scale: 0.0,
                volume_compliance: 1e-4,
            }])
            .unwrap();

        let btn = solver.button_constraints[0];
        let d_before = norm(sub(
            solver.pos[btn.v_button as usize],
            solver.pos[btn.v_hole as usize],
        ));
        let z_before: f32 = solver.pos[..panels[0].pos_3d.len()]
            .iter()
            .map(|p| p[2])
            .sum::<f32>()
            / panels[0].pos_3d.len() as f32;

        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 6,
            gs_iters: 4,
            gravity: [0.0, 0.0, 0.0],
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };
        for _ in 0..8 {
            solver.step(&params).unwrap();
        }
        let d_after = norm(sub(
            solver.pos[btn.v_button as usize],
            solver.pos[btn.v_hole as usize],
        ));
        let z_after: f32 = solver.pos[..panels[0].pos_3d.len()]
            .iter()
            .map(|p| p[2])
            .sum::<f32>()
            / panels[0].pos_3d.len() as f32;
        assert!(
            d_after < d_before * 0.25,
            "engaged button must pull panels together: {d_before} -> {d_after}"
        );
        assert!(
            z_after > z_before + 0.005,
            "positive pressure_pa must inflate panel along +Z normal: {z_before} -> {z_after}"
        );
    }

    /// Helper: build a triangulated rigid box mesh centered at `center` with half-extents `half`.
    fn make_rigid_box(center: [f32; 3], half: [f32; 3]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = half;
        let verts = vec![
            [cx - hx, cy - hy, cz - hz], // 0
            [cx + hx, cy - hy, cz - hz], // 1
            [cx + hx, cy + hy, cz - hz], // 2
            [cx - hx, cy + hy, cz - hz], // 3
            [cx - hx, cy - hy, cz + hz], // 4
            [cx + hx, cy - hy, cz + hz], // 5
            [cx + hx, cy + hy, cz + hz], // 6
            [cx - hx, cy + hy, cz + hz], // 7
        ];
        // Outward-facing CCW triangles
        let tris = vec![
            [4, 5, 6],
            [4, 6, 7], // +Z
            [1, 0, 3],
            [1, 3, 2], // -Z
            [3, 7, 6],
            [3, 6, 2], // +Y (top)
            [0, 1, 5],
            [0, 5, 4], // -Y (bottom)
            [1, 2, 6],
            [1, 6, 5], // +X
            [0, 4, 7],
            [0, 7, 3], // -X
        ];
        (verts, tris)
    }

    #[test]
    fn avbd_schur_paa_beats_plain_vbd_convergence() {
        use garment_ir::{ContactBarrierMode, StrainLimitModel};

        let panel = square_panel("woven", 0.30, 50.0, 0, 0.0, "stiff_woven");
        let mut fab = FabricPhysicsV2::preset("cotton_poplin").unwrap();
        fab.stretch_warp = 7500.0;
        fab.stretch_weft = 7500.0;
        fab.shear = 1200.0;
        fab.bend_warp = 1e-4;
        fab.bend_weft = 1e-4;
        fab.density_gsm = 260.0;
        let fabs = HashMap::from([("stiff_woven".into(), fab)]);

        let build_hanging = || -> GarmentSolver {
            let mut s = GarmentSolver::from_panels(
                std::slice::from_ref(&panel),
                &fabs,
                CompiledSeams::default(),
            )
            .unwrap();
            // Pin top edge (y ~ 0.30)
            let max_y = s.pos.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            for i in 0..s.pos.len() {
                if (s.pos[i][1] - max_y).abs() < 1e-4 {
                    s.inv_mass[i] = 0.0;
                }
            }
            // Start with an initial 1.5% vertical pre-stretch perturbation so internal elastic forces
            // are strongly excited and convergence speed of Schur+PAA vs plain VBD is sharply tested.
            for i in 0..s.pos.len() {
                if s.inv_mass[i] > 0.0 {
                    let dy = max_y - s.pos[i][1];
                    s.pos[i][1] = max_y - dy * 1.015;
                }
            }
            s
        };

        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 1,
            gs_iters: 1,
            damping: 0.15,
            gravity: [0.0, -9.81, 0.0],
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };

        // 1. Plain VBD (no Schur relaxation, no Chebyshev, no PAA)
        let mut s_plain = build_hanging();
        let cfg_plain = SolverConfigV3 {
            paradigm: SolverParadigm::AvbdSchurPaa,
            contact_mode: ContactBarrierMode::LayerShockLegacy,
            strain_model: StrainLimitModel::CubicInexactI5,
            avbd_iters: 24,
            schur_relaxation: 0.0,
            paa_period_k: 0,
            paa_history_m: 6,
            chebyshev_rho: 0.0,
            ..Default::default()
        };
        s_plain.set_config_v3(cfg_plain.clone()).unwrap();

        // 2. Full AvbdSchurPaa (SchurVBD + Chebyshev + Periodic Anderson Acceleration)
        let mut s_schur_paa = build_hanging();
        let cfg_schur_paa = SolverConfigV3 {
            paradigm: SolverParadigm::AvbdSchurPaa,
            contact_mode: ContactBarrierMode::LayerShockLegacy,
            strain_model: StrainLimitModel::CubicInexactI5,
            avbd_iters: 24,
            schur_relaxation: 0.72,
            paa_period_k: 4,
            paa_history_m: 6,
            chebyshev_rho: 0.88,
            ..Default::default()
        };
        s_schur_paa.set_config_v3(cfg_schur_paa.clone()).unwrap();

        // Run identical iteration budget (12 frames)
        for _ in 0..12 {
            s_plain.step(&params).unwrap();
            s_schur_paa.step(&params).unwrap();
        }

        // Verify zero NaNs / infinities
        assert!(s_plain.pos.iter().all(|p| p.iter().all(|c| c.is_finite())));
        assert!(s_schur_paa
            .pos
            .iter()
            .all(|p| p.iter().all(|c| c.is_finite())));

        let (res_plain, e_plain) = avbd::compute_static_residual_and_energy(
            &s_plain.pos,
            &s_plain.inv_mass,
            &s_plain.tri_constraints.items,
            &s_plain.bend_constraints.items,
            &s_plain.seam_constraints.items,
            &s_plain.avbd_state,
            s_plain.welded,
            &params,
            &cfg_plain,
        );
        let (res_sp, e_sp) = avbd::compute_static_residual_and_energy(
            &s_schur_paa.pos,
            &s_schur_paa.inv_mass,
            &s_schur_paa.tri_constraints.items,
            &s_schur_paa.bend_constraints.items,
            &s_schur_paa.seam_constraints.items,
            &s_schur_paa.avbd_state,
            s_schur_paa.welded,
            &params,
            &cfg_schur_paa,
        );

        eprintln!(
            "[Test 1] Plain VBD: res={res_plain:.6e} N, E={e_plain:.6e} J | AvbdSchurPaa: res={res_sp:.6e} N, E={e_sp:.6e} J (ratio={:.3}x)",
            res_plain / res_sp.max(1e-12)
        );
        assert!(
            res_sp < res_plain,
            "AvbdSchurPaa residual ({res_sp:.6e}) must be strictly lower than plain VBD ({res_plain:.6e})"
        );
        assert!(
            e_sp <= e_plain + 1e-6,
            "AvbdSchurPaa energy ({e_sp:.6e}) must not exceed plain VBD ({e_plain:.6e})"
        );
    }

    #[test]
    fn avbd_hard_seam_weld_and_cubic_i5_strain_limit() {
        use garment_ir::{ContactBarrierMode, StrainLimitModel};

        // Two 0.24 m x 0.24 m panels vertically stacked and stitched along bottom/top seam
        let mut p_top = square_panel("top_panel", 0.24, 60.0, 0, 0.0, "heavy_canvas");
        let p_bot = square_panel("bot_panel", 0.24, 60.0, 0, 0.0, "heavy_canvas");
        // Shift p_top up by 0.25 m (10 mm initial seam gap)
        for p in &mut p_top.pos_3d {
            p[1] += 0.25;
        }

        let panels = vec![p_top, p_bot];
        let mut panel_vertex_offsets = HashMap::new();
        let mut panel_meshes = HashMap::new();
        let mut acc = 0u32;
        for pm in &panels {
            panel_vertex_offsets.insert(pm.panel_id.clone(), acc);
            acc += pm.uv.len() as u32;
            panel_meshes.insert(pm.panel_id.clone(), pm.clone());
        }
        let offsets = garment_seam::GarmentPanelOffsets {
            panel_vertex_offsets,
            panel_meshes,
        };
        let seams = vec![garment_ir::SeamSpecV2 {
            id: "waist_seam".into(),
            side_m: vec![garment_ir::EdgeRef {
                panel: "top_panel".into(),
                edge: "bottom".into(),
                t0: 0.0,
                t1: 1.0,
                ..Default::default()
            }],
            side_n: vec![garment_ir::EdgeRef {
                panel: "bot_panel".into(),
                edge: "top".into(),
                t0: 0.0,
                t1: 1.0,
                ..Default::default()
            }],
            reverse: garment_ir::ReverseMode::Reversed,
            anchors: vec![],
            seam_type: garment_ir::SeamType::Flat,
            fold_angle_deg: 180.0,
            fold_strength: 0.0,
            tension: None,
            sublayer: garment_ir::SublayerOrder::Auto,
            tape: None,
            weld: true,
            add_bend_across_weld: false,
            compliance: 1e-6,
            ..Default::default()
        }];
        let compiled =
            garment_seam::compile_seams_elastics_and_trims(&seams, &[], &[], &offsets).unwrap();
        assert!(!compiled.seam_constraints.is_empty());

        let mut fab = FabricPhysicsV2::preset("cotton_poplin").unwrap();
        // Moderate StVK modulus under heavy load so I_5 strain limit actively engages
        fab.stretch_warp = 120.0;
        fab.stretch_weft = 120.0;
        fab.shear = 40.0;
        fab.density_gsm = 600.0;
        fab.strain_limit_warp = 0.05;
        fab.strain_limit_weft = 0.05;
        let fabs = HashMap::from([("heavy_canvas".into(), fab)]);

        let build_stitched = |strain_model: StrainLimitModel| -> GarmentSolver {
            let mut s = GarmentSolver::from_panels(&panels, &fabs, compiled.clone()).unwrap();
            let max_y = s.pos.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            for i in 0..s.pos.len() {
                if (s.pos[i][1] - max_y).abs() < 1e-4 {
                    s.inv_mass[i] = 0.0;
                }
            }
            s.set_config_v3(SolverConfigV3 {
                paradigm: SolverParadigm::AvbdSchurPaa,
                contact_mode: ContactBarrierMode::LayerShockLegacy,
                strain_model,
                avbd_iters: 20,
                schur_relaxation: 0.65,
                paa_period_k: 4,
                paa_history_m: 6,
                chebyshev_rho: 0.85,
                avbd_beta_init: 5.0e4,
                avbd_beta_max: 1.0e8,
                avbd_gamma: 0.99,
                ..Default::default()
            })
            .unwrap();
            s
        };

        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 4,
            damping: 0.12,
            gravity: [0.0, -40.0, 0.0], // heavy vertical load
            enable_body_collision: 0,
            enable_self_collision: 0,
            ..Default::default()
        };

        let mut s_i5 = build_stitched(StrainLimitModel::CubicInexactI5);
        let mut s_no_i5 = build_stitched(StrainLimitModel::HardClampLegacy);

        let mut diag_i5 = DiagnosticsPod::default();
        let mut diag_no_i5 = DiagnosticsPod::default();
        for _ in 0..25 {
            diag_i5 = s_i5.step(&params).unwrap();
            diag_no_i5 = s_no_i5.step(&params).unwrap();
        }

        assert!(s_i5.pos.iter().all(|p| p.iter().all(|c| c.is_finite())));
        eprintln!(
            "[Test 2] AVBD Hard Seam + CubicI5: max_seam_gap_mm={:.4} mm, max_strain_pct={:.2}% (StvkOnly={:.2}%)",
            diag_i5.max_seam_gap_mm, diag_i5.max_strain_pct, diag_no_i5.max_strain_pct
        );

        assert!(
            diag_i5.max_seam_gap_mm < 1.0,
            "hard AVBD seam gap must be < 1.0 mm, got {:.4} mm",
            diag_i5.max_seam_gap_mm
        );
        assert!(
            diag_i5.max_strain_pct < diag_no_i5.max_strain_pct,
            "CubicInexactI5 must reduce max strain ({:.2}%) below StvkOnly ({:.2}%)",
            diag_i5.max_strain_pct,
            diag_no_i5.max_strain_pct
        );
        assert!(
            diag_i5.max_strain_pct < 15.0,
            "CubicInexactI5 must bound strain without explosion, got {:.2}%",
            diag_i5.max_strain_pct
        );
    }

    #[test]
    fn contact_v3_all_three_modes_penetration_free() {
        use garment_ir::{ContactBarrierMode, StrainLimitModel};

        // Horizontal 0.20 m x 0.20 m cloth patch falling onto a wide rigid box whose top face is at y = 0.0
        let mut panel = square_panel("drop_cloth", 0.20, 50.0, 0, 0.0, "cotton_poplin");
        // Orient horizontally in X-Z plane at y = +0.025 m, centered around (0, 0.025, 0)
        for p in &mut panel.pos_3d {
            let x = p[0] - 0.10;
            let z = p[1] - 0.10;
            *p = [x, 0.025, z];
        }
        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);
        let (box_verts, box_tris) = make_rigid_box([0.0, -0.05, 0.0], [0.40, 0.05, 0.40]);

        let modes = [
            ContactBarrierMode::BarrierFilteredThickness,
            ContactBarrierMode::BarrierFreeCcd,
            ContactBarrierMode::LongRangeSmoothDiff,
        ];

        for mode in modes {
            let run_drop = |friction_scale: f32| -> (DiagnosticsPod, f32, f32) {
                let mut solver = GarmentSolver::from_panels(
                    std::slice::from_ref(&panel),
                    &fabs,
                    CompiledSeams::default(),
                )
                .unwrap();
                solver.set_body_collider(box_verts.clone(), box_tris.clone());
                // Give initial lateral velocity along +X so friction acts during contact
                for v in &mut solver.vel {
                    v[0] = 0.35;
                }
                solver
                    .set_config_v3(SolverConfigV3 {
                        paradigm: SolverParadigm::AvbdSchurPaa,
                        contact_mode: mode,
                        strain_model: StrainLimitModel::CubicInexactI5,
                        avbd_iters: 12,
                        schur_relaxation: 0.55,
                        paa_period_k: 4,
                        paa_history_m: 5,
                        chebyshev_rho: 0.80,
                        barrier_dhat_mm: 4.0,
                        barrier_eta_mm: 1.0,
                        long_range_sigma_mm: 15.0,
                        ..Default::default()
                    })
                    .unwrap();

                let params = SolverParamsPod {
                    dt: 1.0 / 60.0,
                    substeps: 4,
                    damping: 0.03,
                    gravity: [0.0, -9.81, 0.0],
                    enable_body_collision: 1,
                    enable_self_collision: 1,
                    contact_stiffness: 1.0,
                    friction_scale,
                    ..Default::default()
                };

                let mut last_diag = DiagnosticsPod::default();
                for _ in 0..24 {
                    last_diag = solver.step(&params).unwrap();
                }
                assert!(
                    solver.pos.iter().all(|p| p.iter().all(|c| c.is_finite())),
                    "non-finite vertex position in mode {mode:?}"
                );
                let min_y = solver
                    .pos
                    .iter()
                    .map(|p| p[1])
                    .fold(f32::INFINITY, f32::min);
                let mean_x =
                    solver.pos.iter().map(|p| p[0]).sum::<f32>() / solver.pos.len() as f32;
                (last_diag, min_y, mean_x)
            };

            let (diag_fric, min_y_fric, mean_x_fric) = run_drop(1.5);
            let (_diag_zero, _min_y_zero, mean_x_zero) = run_drop(0.0);

            eprintln!(
                "[Test 3] Mode={mode:?}: max_pen_mm={:.4} mm, min_y={:.5} m, mean_x(fric=1.5)={:.5} m vs mean_x(fric=0)={:.5} m",
                diag_fric.max_penetration_mm, min_y_fric, mean_x_fric, mean_x_zero
            );
            assert!(
                min_y_fric >= -0.0015,
                "cloth penetrated box top face (y=0) in mode {mode:?}: min_y={min_y_fric:.5} m"
            );
            assert!(
                diag_fric.max_penetration_mm < 2.0,
                "excessive body penetration in mode {mode:?}: {:.4} mm",
                diag_fric.max_penetration_mm
            );
            assert!(
                mean_x_fric < mean_x_zero,
                "friction must resist tangential slip in mode {mode:?}: fric={mean_x_fric:.5} vs zero={mean_x_zero:.5}"
            );
        }
    }

    #[test]
    fn adjoint_sensitivity_matches_central_finite_differences() {
        use garment_ir::{ContactBarrierMode, StrainLimitModel};

        // Build a small pinned cloth panel (0.20 m x 0.20 m) settled to tight static equilibrium
        // under AvbdSchurPaa. Perturb stretch_warp, density_gsm, and pattern_scale_u and compare
        // analytic implicit-adjoint gradients against central finite differences.
        let build_and_settle =
            |stretch_warp: f32, density_gsm: f32, scale_u: f32| -> GarmentSolver {
                let mut panel = square_panel("adj_panel", 0.20, 66.0, 0, 0.0, "adj_fab");
                if (scale_u - 1.0).abs() > 1e-12 {
                    for uv in &mut panel.uv {
                        uv[0] *= scale_u;
                    }
                }
                let mut fab = FabricPhysicsV2::preset("cotton_poplin").unwrap();
                fab.stretch_warp = stretch_warp;
                fab.stretch_weft = 320.0;
                fab.shear = 120.0;
                fab.poisson_ratio = 0.20;
                fab.bend_warp = 1e-5;
                fab.bend_weft = 1e-5;
                fab.density_gsm = density_gsm;
                fab.strain_limit_warp = 0.50;
                fab.strain_limit_weft = 0.50;
                let fabs = HashMap::from([("adj_fab".into(), fab)]);

                let mut solver = GarmentSolver::from_panels(
                    std::slice::from_ref(&panel),
                    &fabs,
                    CompiledSeams::default(),
                )
                .unwrap();

                let min_x = solver
                    .pos
                    .iter()
                    .map(|p| p[0])
                    .fold(f32::INFINITY, f32::min);
                for i in 0..solver.pos.len() {
                    if (solver.pos[i][0] - min_x).abs() < 1e-4 {
                        solver.inv_mass[i] = 0.0;
                    }
                }

                solver
                    .set_config_v3(SolverConfigV3 {
                        paradigm: SolverParadigm::AvbdSchurPaa,
                        contact_mode: ContactBarrierMode::LayerShockLegacy,
                        strain_model: StrainLimitModel::HardClampLegacy,
                        avbd_iters: 30,
                        schur_relaxation: 0.65,
                        paa_period_k: 4,
                        paa_history_m: 6,
                        chebyshev_rho: 0.85,
                        enable_adjoint: true,
                        ..Default::default()
                    })
                    .unwrap();

                // Pull strongly along +X (warp) and slightly along -Y so membrane is strictly in tension
                // with unique, well-conditioned static equilibrium.
                let params = SolverParamsPod {
                    dt: 1.0 / 30.0,
                    substeps: 2,
                    damping: 0.45,
                    gravity: [15.0, -4.0, 0.0],
                    enable_body_collision: 0,
                    enable_self_collision: 0,
                    ..Default::default()
                };
                for _ in 0..90 {
                    solver.step(&params).unwrap();
                }
                solver
            };

        let base_kw = 400.0_f32;
        let base_gsm = 300.0_f32;
        let base_su = 1.0_f32;

        let base_solver = build_and_settle(base_kw, base_gsm, base_su);
        let (base_res, _) = avbd::compute_static_residual_and_energy(
            &base_solver.pos,
            &base_solver.inv_mass,
            &base_solver.tri_constraints.items,
            &base_solver.bend_constraints.items,
            &base_solver.seam_constraints.items,
            &base_solver.avbd_state,
            base_solver.welded,
            &base_solver.params,
            &base_solver.config_v3,
        );

        // Target shifted slightly along +X and -Y from equilibrium so grad_x L is well-defined
        let target: Vec<[f32; 3]> = base_solver
            .pos
            .iter()
            .map(|&p| [p[0] + 0.02, p[1] - 0.01, p[2]])
            .collect();
        let weights = vec![1.0_f32; base_solver.pos.len()];

        let eval_loss = |s: &GarmentSolver| -> f64 {
            let mut l = 0.0_f64;
            for i in 0..s.pos.len() {
                let dx = s.pos[i][0] as f64 - target[i][0] as f64;
                let dy = s.pos[i][1] as f64 - target[i][1] as f64;
                let dz = s.pos[i][2] as f64 - target[i][2] as f64;
                l += 0.5 * (weights[i] as f64) * (dx * dx + dy * dy + dz * dz);
            }
            l
        };

        let rep = base_solver
            .compute_adjoint_sensitivity(&target, &weights)
            .unwrap();

        // Central finite differences
        let eps_kw = 4.0_f32;
        let l_kw_p = eval_loss(&build_and_settle(base_kw + eps_kw, base_gsm, base_su));
        let l_kw_m = eval_loss(&build_and_settle(base_kw - eps_kw, base_gsm, base_su));
        let fd_kw = (l_kw_p - l_kw_m) / (2.0 * eps_kw as f64);

        let eps_gsm = 3.0_f32;
        let l_gsm_p = eval_loss(&build_and_settle(base_kw, base_gsm + eps_gsm, base_su));
        let l_gsm_m = eval_loss(&build_and_settle(base_kw, base_gsm - eps_gsm, base_su));
        let fd_gsm = (l_gsm_p - l_gsm_m) / (2.0 * eps_gsm as f64);

        let eps_su = 0.005_f32;
        let l_su_p = eval_loss(&build_and_settle(base_kw, base_gsm, base_su + eps_su));
        let l_su_m = eval_loss(&build_and_settle(base_kw, base_gsm, base_su - eps_su));
        let fd_su = (l_su_p - l_su_m) / (2.0 * eps_su as f64);

        let rel_err = |a: f64, b: f64| -> f64 { (a - b).abs() / b.abs().max(1e-12) };
        let err_kw = rel_err(rep.d_loss_d_stretch_warp, fd_kw);
        let err_gsm = rel_err(rep.d_loss_d_density_gsm, fd_gsm);
        let err_su = rel_err(rep.d_loss_d_pattern_scale_u, fd_su);

        eprintln!(
            "[Test 4] Static res={base_res:.3e} N, PCG iters={}, PCG res={:.3e}",
            rep.adjoint_cg_iters, rep.adjoint_residual
        );
        eprintln!(
            "  dL/d(stretch_warp):    analytic={:.6e} vs FD={:.6e} (rel_err={:.2}%)",
            rep.d_loss_d_stretch_warp,
            fd_kw,
            err_kw * 100.0
        );
        eprintln!(
            "  dL/d(density_gsm):     analytic={:.6e} vs FD={:.6e} (rel_err={:.2}%)",
            rep.d_loss_d_density_gsm,
            fd_gsm,
            err_gsm * 100.0
        );
        eprintln!(
            "  dL/d(pattern_scale_u): analytic={:.6e} vs FD={:.6e} (rel_err={:.2}%)",
            rep.d_loss_d_pattern_scale_u,
            fd_su,
            err_su * 100.0
        );

        assert!(
            rep.d_loss_d_stretch_warp * fd_kw > 0.0 && err_kw < 0.10,
            "d_loss_d_stretch_warp mismatch: analytic={} vs FD={} (rel_err={:.2}%)",
            rep.d_loss_d_stretch_warp,
            fd_kw,
            err_kw * 100.0
        );
        assert!(
            rep.d_loss_d_density_gsm * fd_gsm > 0.0 && err_gsm < 0.10,
            "d_loss_d_density_gsm mismatch: analytic={} vs FD={} (rel_err={:.2}%)",
            rep.d_loss_d_density_gsm,
            fd_gsm,
            err_gsm * 100.0
        );
        assert!(
            rep.d_loss_d_pattern_scale_u * fd_su > 0.0 && err_su < 0.10,
            "d_loss_d_pattern_scale_u mismatch: analytic={} vs FD={} (rel_err={:.2}%)",
            rep.d_loss_d_pattern_scale_u,
            fd_su,
            err_su * 100.0
        );
    }

    /// Helper to build a rectangular `PanelSpecV2` with semantic edges (`bottom`, `right`, `top`, `left`).
    fn rect_spec(id: &str, w: f32, h: f32, particle_mm: f32, layer: i32, fabric: &str) -> garment_ir::PanelSpecV2 {
        use garment_ir::{NamedEdge, PanelSpecV2};
        PanelSpecV2 {
            id: id.into(),
            fabric: fabric.into(),
            layer,
            grain_deg: 0.0,
            particle_distance_mm: particle_mm,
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
            ..Default::default()
        }
    }

    /// Helper to step a solver using either `XpbdLegacy` or `AvbdSchurPaa`.
    fn run_frames_paradigm(
        solver: &mut GarmentSolver,
        paradigm: SolverParadigm,
        frames: usize,
    ) -> DiagnosticsPod {
        let params = solver.params;
        let mut last = DiagnosticsPod::default();
        for _ in 0..frames {
            last = match paradigm {
                SolverParadigm::XpbdLegacy => solver.step(&params).unwrap(),
                SolverParadigm::AvbdSchurPaa => solver.step_v3().unwrap(),
            };
        }
        last
    }

    fn make_offsets(meshes: &[PanelMesh]) -> garment_seam::GarmentPanelOffsets {
        let mut panel_vertex_offsets = HashMap::new();
        let mut panel_meshes = HashMap::new();
        let mut off = 0u32;
        for m in meshes {
            panel_vertex_offsets.insert(m.panel_id.clone(), off);
            off += m.uv.len() as u32;
            panel_meshes.insert(m.panel_id.clone(), m.clone());
        }
        garment_seam::GarmentPanelOffsets {
            panel_vertex_offsets,
            panel_meshes,
        }
    }

    #[test]
    fn md_core_freeze_and_deactivate_behavior_both_solvers() {
        use garment_ir::{EdgeRef, SeamSpecV2};
        use garment_mesh::mesh_panel;
        use garment_seam::compile_seams_with_specs;

        let fabs = HashMap::from([(
            "cotton_poplin".into(),
            FabricPhysicsV2::preset("cotton_poplin").unwrap(),
        )]);

        for paradigm in [SolverParadigm::XpbdLegacy, SolverParadigm::AvbdSchurPaa] {
            // --- 1. Freeze: frozen lower panel stays at 0 displacement and blocks falling cloth ---
            let mut frozen_panel = rect_spec("frozen_floor", 0.30, 0.30, 50.0, 0, "cotton_poplin");
            frozen_panel.frozen = true;
            frozen_panel.thickness_mm = 2.0;

            let mut active_panel = rect_spec("falling_top", 0.16, 0.16, 50.0, 1, "cotton_poplin");
            active_panel.thickness_mm = 2.0;

            let mut m_frozen = mesh_panel(&frozen_panel).unwrap();
            let mut m_active = mesh_panel(&active_panel).unwrap();
            let n_f = m_frozen.uv.len();

            // Place frozen panel horizontally at y = 0.0, active panel horizontally at y = 0.03 above it
            for (i, &[u, v]) in m_frozen.uv.iter().enumerate() {
                m_frozen.pos_3d[i] = [u - 0.15, 0.0, v - 0.15];
            }
            for (i, &[u, v]) in m_active.uv.iter().enumerate() {
                m_active.pos_3d[i] = [u - 0.08, 0.03, v - 0.08];
            }
            let pos_frozen_orig = m_frozen.pos_3d.clone();

            let mut solver = GarmentSolver::from_panels(
                &[m_frozen.clone(), m_active.clone()],
                &fabs,
                CompiledSeams::default(),
            )
            .unwrap();
            solver.params.substeps = 4;
            solver.params.gs_iters = 8;
            solver.params.enable_body_collision = 0;
            solver.params.enable_self_collision = 1;
            solver.params.post_collision_passes = 3;
            solver.config_v3.contact_mode = garment_ir::ContactBarrierMode::BarrierFreeCcd;

            run_frames_paradigm(&mut solver, paradigm, 25);

            let max_frozen_disp = (0..n_f)
                .map(|i| norm(sub(solver.pos[i], pos_frozen_orig[i])))
                .fold(0.0_f32, f32::max);
            assert!(
                max_frozen_disp < 1e-6,
                "[{paradigm:?}] Frozen panel moved by {max_frozen_disp:.6} m!"
            );
            let min_active_y = solver.pos[n_f..]
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min);
            assert!(
                min_active_y >= -0.002,
                "[{paradigm:?}] Unfrozen cloth tunneled through frozen panel: min_y={min_active_y:.4} m"
            );

            // --- 2. Deactivate: stays at 0 displacement, does NOT block falling cloth, skips seam ---
            let mut deact_panel = rect_spec("deact_floor", 0.30, 0.30, 50.0, 0, "cotton_poplin");
            deact_panel.deactivated = true;
            deact_panel.deactivate_sewing = true;

            let mut m_deact = mesh_panel(&deact_panel).unwrap();
            for (i, &[u, v]) in m_deact.uv.iter().enumerate() {
                m_deact.pos_3d[i] = [u - 0.15, 0.0, v - 0.15];
            }
            let seam = SeamSpecV2 {
                id: "deact_seam".into(),
                side_m: vec![EdgeRef::boundary("deact_floor", "top", 0.0, 1.0)],
                side_n: vec![EdgeRef::boundary("falling_top", "bottom", 0.0, 1.0)],
                ..Default::default()
            };
            let offsets = make_offsets(&[m_deact.clone(), m_active.clone()]);
            let pmap = HashMap::from([
                ("deact_floor".into(), deact_panel),
                ("falling_top".into(), active_panel),
            ]);
            let compiled =
                compile_seams_with_specs(&[seam], &[], &[], &offsets, &pmap).unwrap();
            assert!(
                compiled.seam_constraints.is_empty(),
                "Seam touching deactivated panel (deactivate_sewing=true) should be skipped!"
            );

            let mut solver_d =
                GarmentSolver::from_panels(&[m_deact, m_active], &fabs, compiled).unwrap();
            solver_d.params.substeps = 4;
            solver_d.params.enable_body_collision = 0;
            solver_d.params.enable_self_collision = 1;
            solver_d.config_v3.contact_mode = garment_ir::ContactBarrierMode::BarrierFreeCcd;

            run_frames_paradigm(&mut solver_d, paradigm, 25);

            let max_deact_disp = (0..n_f)
                .map(|i| norm(sub(solver_d.pos[i], pos_frozen_orig[i])))
                .fold(0.0_f32, f32::max);
            assert!(
                max_deact_disp < 1e-6,
                "[{paradigm:?}] Deactivated panel moved by {max_deact_disp:.6} m!"
            );
            let mean_active_y = solver_d.pos[n_f..].iter().map(|p| p[1]).sum::<f32>()
                / (solver_d.pos.len() - n_f) as f32;
            assert!(
                mean_active_y < -0.15,
                "[{paradigm:?}] Falling cloth was blocked by deactivated panel: mean_y={mean_active_y:.4} m"
            );
        }
    }

    #[test]
    fn md_core_strengthen_pin_tack_and_zipper_both_solvers() {
        use garment_ir::{PinSpec, TackKind, TackSpec, ZipperSpec};
        use garment_mesh::mesh_panel;
        use garment_seam::compile_md_core_trims;

        let mut fab_soft = FabricPhysicsV2::preset("cotton_poplin").unwrap();
        fab_soft.bend_warp = 0.05;
        fab_soft.bend_weft = 0.05;
        let fabs = HashMap::from([
            (
                "cotton_poplin".into(),
                FabricPhysicsV2::preset("cotton_poplin").unwrap(),
            ),
            ("soft_silk".into(), fab_soft),
        ]);

        for paradigm in [SolverParadigm::XpbdLegacy, SolverParadigm::AvbdSchurPaa] {
            // --- 1. Strengthen reduces cantilever gravity sag ---
            let mut base_panel = rect_spec("cantilever", 0.24, 0.16, 40.0, 0, "soft_silk");
            base_panel.strengthened = false;
            let mut strong_panel = base_panel.clone();
            strong_panel.strengthened = true;
            strong_panel.strengthen_scale = 5.0;

            let mut m_base = mesh_panel(&base_panel).unwrap();
            let mut m_strong = mesh_panel(&strong_panel).unwrap();
            for (i, &[u, v]) in m_base.uv.iter().enumerate() {
                m_base.pos_3d[i] = [u, 0.5, v];
            }
            for (i, &[u, v]) in m_strong.uv.iter().enumerate() {
                m_strong.pos_3d[i] = [u, 0.5, v];
            }

            let mut s_base =
                GarmentSolver::from_panels(&[m_base.clone()], &fabs, CompiledSeams::default())
                    .unwrap();
            let mut s_strong =
                GarmentSolver::from_panels(&[m_strong], &fabs, CompiledSeams::default()).unwrap();
            for (i, &[u, _]) in m_base.uv.iter().enumerate() {
                if u <= 0.045 {
                    s_base.inv_mass[i] = 0.0;
                    s_strong.inv_mass[i] = 0.0;
                }
            }
            s_base.params.enable_body_collision = 0;
            s_base.params.enable_self_collision = 0;
            s_strong.params.enable_body_collision = 0;
            s_strong.params.enable_self_collision = 0;

            run_frames_paradigm(&mut s_base, paradigm, 15);
            run_frames_paradigm(&mut s_strong, paradigm, 15);

            let tip_y = |s: &GarmentSolver| -> f32 {
                let mut sum = 0.0;
                let mut cnt = 0;
                for (i, &[u, _]) in m_base.uv.iter().enumerate() {
                    if u >= 0.22 {
                        sum += s.pos[i][1];
                        cnt += 1;
                    }
                }
                sum / cnt.max(1) as f32
            };
            let sag_base = 0.5 - tip_y(&s_base);
            let sag_strong = 0.5 - tip_y(&s_strong);
            assert!(
                sag_strong < sag_base * 0.90,
                "[{paradigm:?}] Strengthen did not reduce cantilever sag: strong={sag_strong:.4} m vs base={sag_base:.4} m"
            );

            // --- 2. Pin (< 1.0 mm) & PanelToAvatar Tack (< 2.0 mm) ---
            let panel = rect_spec("pinned", 0.20, 0.20, 50.0, 0, "cotton_poplin");
            let mut mesh = mesh_panel(&panel).unwrap();
            for (i, &[u, v]) in mesh.uv.iter().enumerate() {
                mesh.pos_3d[i] = [u, 1.0 + v, 0.0];
            }
            let mut s_pt =
                GarmentSolver::from_panels(&[mesh], &fabs, CompiledSeams::default()).unwrap();
            s_pt.params.enable_body_collision = 0;
            s_pt.params.enable_self_collision = 0;
            let pin_target = [0.0, 1.20, 0.0];
            let tack_target = [0.20, 1.20, 0.0];
            let pin = PinSpec {
                id: "p1".into(),
                group: "top".into(),
                panel_id: "pinned".into(),
                uv: [0.0, 0.20],
                target_xyz: Some(pin_target),
                stiffness: 1.0e5,
                enabled: true,
            };
            let avatar_tack = TackSpec {
                id: "t_av".into(),
                kind: TackKind::PanelToAvatar,
                panel_a: "pinned".into(),
                uv_a: [0.20, 0.20],
                panel_b: None,
                uv_b: None,
                avatar_xyz: Some(tack_target),
                rest_length_mm: 0.0,
                stiffness: 1.0e5,
                enabled: true,
            };
            let n_added = s_pt.set_pins_and_tacks(&[pin], &[avatar_tack]).unwrap();
            assert_eq!(n_added, 2);
            let v_pin = s_pt.pin_tacks[0].cloth_v as usize;
            let v_tack = s_pt.pin_tacks[1].cloth_v as usize;

            run_frames_paradigm(&mut s_pt, paradigm, 25);

            let pin_err_mm = norm(sub(s_pt.pos[v_pin], pin_target)) * 1000.0;
            let tack_err_mm = norm(sub(s_pt.pos[v_tack], tack_target)) * 1000.0;
            assert!(
                pin_err_mm < 1.0,
                "[{paradigm:?}] Pin error {pin_err_mm:.3} mm exceeded 1.0 mm"
            );
            assert!(
                tack_err_mm < 2.0,
                "[{paradigm:?}] PanelToAvatar Tack error {tack_err_mm:.3} mm exceeded 2.0 mm"
            );

            // --- 3. PanelToPanel Tack (< 2.0 mm) ---
            let p_a = rect_spec("pa", 0.16, 0.16, 40.0, 0, "cotton_poplin");
            let p_b = rect_spec("pb", 0.16, 0.16, 40.0, 0, "cotton_poplin");
            let mut ma = mesh_panel(&p_a).unwrap();
            let mut mb = mesh_panel(&p_b).unwrap();
            for (i, &[u, v]) in ma.uv.iter().enumerate() {
                ma.pos_3d[i] = [u, 1.0 + v, 0.0];
            }
            for (i, &[u, v]) in mb.uv.iter().enumerate() {
                mb.pos_3d[i] = [u + 0.18, 1.0 + v, 0.0];
            }
            let mut s_p2p =
                GarmentSolver::from_panels(&[ma, mb], &fabs, CompiledSeams::default()).unwrap();
            s_p2p.params.enable_body_collision = 0;
            s_p2p.params.enable_self_collision = 0;
            s_p2p.params.gravity = [0.0, 0.0, 0.0];
            let p2p_tack = TackSpec {
                id: "t_p2p".into(),
                kind: TackKind::PanelToPanel,
                panel_a: "pa".into(),
                uv_a: [0.16, 0.08],
                panel_b: Some("pb".into()),
                uv_b: Some([0.0, 0.08]),
                avatar_xyz: None,
                rest_length_mm: 0.0,
                stiffness: 1.0e6,
                enabled: true,
            };
            s_p2p.set_pins_and_tacks(&[], &[p2p_tack]).unwrap();
            let sc_tack = s_p2p.seam_constraints.items[0];
            run_frames_paradigm(&mut s_p2p, paradigm, 25);
            let p2p_gap_mm = norm(sub(
                s_p2p.pos[sc_tack.v_a as usize],
                s_p2p.pos[sc_tack.v_b as usize],
            )) * 1000.0;
            assert!(
                p2p_gap_mm < 2.0,
                "[{paradigm:?}] PanelToPanel Tack gap {p2p_gap_mm:.3} mm exceeded 2.0 mm"
            );

            // --- 4. Zipper: open_ratio = 0.0 closes < 1 mm; open_ratio = 0.5 opens top half cleanly ---
            let zl = rect_spec("zip_l", 0.16, 0.30, 50.0, 0, "cotton_poplin");
            let zr = rect_spec("zip_r", 0.16, 0.30, 50.0, 0, "cotton_poplin");
            let mut mzl = mesh_panel(&zl).unwrap();
            let mut mzr = mesh_panel(&zr).unwrap();
            let n_zl = mzl.uv.len();
            for (i, &[u, v]) in mzl.uv.iter().enumerate() {
                mzl.pos_3d[i] = [u - 0.18, v, 0.0];
            }
            for (i, &[u, v]) in mzr.uv.iter().enumerate() {
                mzr.pos_3d[i] = [u + 0.02, v, 0.0];
            }
            let z_offsets = make_offsets(&[mzl.clone(), mzr.clone()]);
            let z_pmap = HashMap::from([("zip_l".into(), zl), ("zip_r".into(), zr)]);

            // 4a. Closed zipper (open_ratio = 0.0)
            let zip_closed = ZipperSpec {
                id: "z_closed".into(),
                panel_a: "zip_l".into(),
                edge_a: "right".into(),
                panel_b: "zip_r".into(),
                edge_b: "left".into(),
                open_ratio: 0.0,
                tape_width_mm: 12.0,
                teeth_gauge_mm: 5.0,
                slider_style: "standard".into(),
                reverse: false,
            };
            let mut c_closed = CompiledSeams::default();
            compile_md_core_trims(
                &z_offsets,
                Some(&z_pmap),
                &[],
                &[zip_closed],
                &[],
                &[],
                &mut c_closed,
            )
            .unwrap();
            let mut s_zc =
                GarmentSolver::from_panels(&[mzl.clone(), mzr.clone()], &fabs, c_closed).unwrap();
            s_zc.params.enable_body_collision = 0;
            s_zc.params.enable_self_collision = 0;
            s_zc.params.gravity = [0.0, 0.0, 0.0];
            run_frames_paradigm(&mut s_zc, paradigm, 30);
            let max_closed_gap_mm = s_zc
                .seam_constraints
                .items
                .iter()
                .filter(|sc| sc.is_elastic == 0 && sc.is_taped == 0)
                .map(|sc| norm(sub(s_zc.pos[sc.v_a as usize], s_zc.pos[sc.v_b as usize])) * 1000.0)
                .fold(0.0_f32, f32::max);
            assert!(
                max_closed_gap_mm < 1.0,
                "[{paradigm:?}] Closed zipper (open_ratio=0.0) gap {max_closed_gap_mm:.3} mm exceeded 1.0 mm"
            );

            // 4b. Half-open zipper (open_ratio = 0.5)
            // Note: zip_l's "right" edge runs bottom->top (t=0 at y=0, t=1 at y=0.30).
            // `compile_md_core_trims` leaves t < open_ratio free (bottom half) and stitches t >= open_ratio (top half).
            let zip_half = ZipperSpec {
                id: "z_half".into(),
                panel_a: "zip_l".into(),
                edge_a: "right".into(),
                panel_b: "zip_r".into(),
                edge_b: "left".into(),
                open_ratio: 0.5,
                tape_width_mm: 12.0,
                teeth_gauge_mm: 5.0,
                slider_style: "standard".into(),
                reverse: false,
            };
            let mut c_half = CompiledSeams::default();
            compile_md_core_trims(
                &z_offsets,
                Some(&z_pmap),
                &[],
                &[zip_half],
                &[],
                &[],
                &mut c_half,
            )
            .unwrap();
            let mut s_zh =
                GarmentSolver::from_panels(&[mzl.clone(), mzr.clone()], &fabs, c_half).unwrap();
            s_zh.params.enable_body_collision = 0;
            s_zh.params.enable_self_collision = 0;
            s_zh.params.gravity = [0.0, 0.0, 0.0];
            // Pull outer-bottom corners apart so the unzipped t < 0.5 half opens cleanly
            let mut pin_open_l = None;
            let mut pin_open_r = None;
            for (i, &[u, v]) in mzl.uv.iter().enumerate() {
                if u <= 0.01 && v <= 0.01 {
                    pin_open_l = Some(i);
                }
            }
            for (i, &[u, v]) in mzr.uv.iter().enumerate() {
                if u >= 0.15 && v <= 0.01 {
                    pin_open_r = Some(n_zl + i);
                }
            }
            if let (Some(il), Some(ir)) = (pin_open_l, pin_open_r) {
                s_zh.inv_mass[il] = 0.0;
                s_zh.pos[il][0] -= 0.04;
                s_zh.inv_mass[ir] = 0.0;
                s_zh.pos[ir][0] += 0.04;
            }
            run_frames_paradigm(&mut s_zh, paradigm, 30);

            let closed_half_gap_mm = s_zh
                .seam_constraints
                .items
                .iter()
                .filter(|sc| sc.is_elastic == 0 && sc.is_taped == 0)
                .map(|sc| norm(sub(s_zh.pos[sc.v_a as usize], s_zh.pos[sc.v_b as usize])) * 1000.0)
                .fold(0.0_f32, f32::max);
            let bot_l = mzl
                .uv
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    ((a[0] - 0.16).hypot(a[1])).total_cmp(&((b[0] - 0.16).hypot(b[1])))
                })
                .unwrap()
                .0;
            let bot_r = n_zl
                + mzr
                    .uv
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| (a[0].hypot(a[1])).total_cmp(&(b[0].hypot(b[1]))))
                    .unwrap()
                    .0;
            let open_half_gap_mm = norm(sub(s_zh.pos[bot_l], s_zh.pos[bot_r])) * 1000.0;
            assert!(
                closed_half_gap_mm < 1.0 && open_half_gap_mm > 15.0,
                "[{paradigm:?}] Half-open zipper failed: closed_gap={closed_half_gap_mm:.3} mm, open_gap={open_half_gap_mm:.3} mm"
            );
        }
    }

    #[test]
    fn md_core_fold_press_shrinkage_steam_solidify_tape_and_custom_obj_both_solvers() {
        use garment_ir::{
            AvatarSpec, EdgeRef, InternalLine, SeamLineType, SeamSpecV2, SeamTapeSpec,
            SteamZoneSpec,
        };
        use garment_mesh::mesh_panel;
        use garment_seam::{compile_md_core_trims, compile_seams_with_specs};

        let mut jersey = FabricPhysicsV2::preset("cotton_poplin").unwrap();
        jersey.density_gsm = 220.0;
        jersey.stretch_warp = 5.0;
        jersey.stretch_weft = 5.0;
        jersey.shear = 2.0;
        jersey.strain_limit_warp = 0.40;
        jersey.strain_limit_weft = 0.40;
        let fabs = HashMap::from([
            (
                "cotton_poplin".into(),
                FabricPhysicsV2::preset("cotton_poplin").unwrap(),
            ),
            ("soft_jersey".into(), jersey),
        ]);

        for paradigm in [SolverParadigm::XpbdLegacy, SolverParadigm::AvbdSchurPaa] {
            // --- 1. InternalLineFold (120 deg interior -> 60 deg dihedral deviation from flat) ---
            let mut fold_panel = rect_spec("pleat", 0.24, 0.24, 40.0, 0, "cotton_poplin");
            fold_panel.internal_lines.push(InternalLine {
                id: "fold_mid".into(),
                points_2d: vec![[0.0, 0.12], [0.24, 0.12]],
                fold_angle_deg: Some(120.0),
                fold_strength: 60.0,
            });
            let mut m_fold = mesh_panel(&fold_panel).unwrap();
            for (i, &[u, v]) in m_fold.uv.iter().enumerate() {
                m_fold.pos_3d[i] = [u, v, 0.0];
            }
            let mut s_fold =
                GarmentSolver::from_panels(&[m_fold.clone()], &fabs, CompiledSeams::default())
                    .unwrap();
            s_fold.params.enable_body_collision = 0;
            s_fold.params.enable_self_collision = 0;
            s_fold.params.gravity = [0.0, 0.0, 0.0];
            s_fold.params.damping = 0.08;
            // Pin lower edge so upper half swings into a crisp fold
            for (i, &[_, v]) in m_fold.uv.iter().enumerate() {
                if v <= 0.01 {
                    s_fold.inv_mass[i] = 0.0;
                }
            }
            // Tiny out-of-plane seed on upper half to break exact coplanar saddle symmetry
            for (i, &[_, v]) in m_fold.uv.iter().enumerate() {
                if v > 0.125 {
                    s_fold.pos[i][2] = 0.002 * (v - 0.12) / 0.12;
                }
            }
            run_frames_paradigm(&mut s_fold, paradigm, 40);

            let fold_angles_deg: Vec<f32> = s_fold
                .bend_constraints
                .items
                .iter()
                .filter(|b| b.is_seam_fold == 1)
                .filter_map(|b| {
                    signed_dihedral_angle(
                        s_fold.pos[b.v[0] as usize],
                        s_fold.pos[b.v[1] as usize],
                        s_fold.pos[b.v[2] as usize],
                        s_fold.pos[b.v[3] as usize],
                    )
                    .map(|a| a.abs().to_degrees())
                })
                .collect();
            assert!(
                !fold_angles_deg.is_empty(),
                "[{paradigm:?}] Expected internal-line fold bends to be generated"
            );
            let mean_fold_dev =
                fold_angles_deg.iter().sum::<f32>() / fold_angles_deg.len() as f32;
            let interior_deg = 180.0 - mean_fold_dev;
            assert!(
                (interior_deg - 120.0).abs() < 25.0 && mean_fold_dev > 25.0,
                "[{paradigm:?}] InternalLineFold failed to bend toward 120 deg: interior={interior_deg:.1} deg (dev={mean_fold_dev:.1} deg)"
            );

            // --- 2. Press (SeamLineType::Turned = 180 deg flat-pressed seam) ---
            let pa_p = rect_spec("press_l", 0.16, 0.16, 40.0, 0, "cotton_poplin");
            let pb_p = rect_spec("press_r", 0.16, 0.16, 40.0, 0, "cotton_poplin");
            let mut mpa = mesh_panel(&pa_p).unwrap();
            let mut mpb = mesh_panel(&pb_p).unwrap();
            let c45 = std::f32::consts::FRAC_1_SQRT_2;
            for (i, &[u, v]) in mpa.uv.iter().enumerate() {
                let d = 0.16 - u;
                mpa.pos_3d[i] = [-d * c45, v, -d * c45];
            }
            for (i, &[u, v]) in mpb.uv.iter().enumerate() {
                let d = u;
                mpb.pos_3d[i] = [d * c45, v, -d * c45];
            }
            let p_offsets = make_offsets(&[mpa.clone(), mpb.clone()]);
            let p_pmap = HashMap::from([("press_l".into(), pa_p), ("press_r".into(), pb_p)]);

            let seam_custom = SeamSpecV2 {
                id: "s_press".into(),
                side_m: vec![EdgeRef::boundary("press_l", "right", 0.0, 1.0)],
                side_n: vec![EdgeRef::boundary("press_r", "left", 0.0, 1.0)],
                reverse: garment_ir::ReverseMode::Reversed,
                seam_line_type: SeamLineType::Custom,
                fold_strength: 0.0,
                ..Default::default()
            };
            let mut seam_turned = seam_custom.clone();
            seam_turned.seam_line_type = SeamLineType::Turned;

            let c_unpressed =
                compile_seams_with_specs(&[seam_custom], &[], &[], &p_offsets, &p_pmap).unwrap();
            let c_pressed =
                compile_seams_with_specs(&[seam_turned], &[], &[], &p_offsets, &p_pmap).unwrap();
            assert!(
                !c_pressed.seam_fold_bends.is_empty(),
                "Turned seam should generate cross-seam fold bends"
            );

            let mut s_unp =
                GarmentSolver::from_panels(&[mpa.clone(), mpb.clone()], &fabs, c_unpressed)
                    .unwrap();
            let mut s_prs =
                GarmentSolver::from_panels(&[mpa, mpb], &fabs, c_pressed).unwrap();
            for s in [&mut s_unp, &mut s_prs] {
                s.params.enable_body_collision = 0;
                s.params.enable_self_collision = 0;
                s.params.gravity = [0.0, 0.0, 0.0];
                s.params.damping = 0.10;
            }
            run_frames_paradigm(&mut s_unp, paradigm, 30);
            run_frames_paradigm(&mut s_prs, paradigm, 30);

            let tent_depth = |s: &GarmentSolver| -> f32 {
                let z_min = s.pos.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
                let z_max = s.pos.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
                z_max - z_min
            };
            let d_unp = tent_depth(&s_unp);
            let d_prs = tent_depth(&s_prs);
            assert!(
                d_prs < d_unp * 0.75,
                "[{paradigm:?}] Turned/Press seam failed to flatten 90-deg tent: pressed_depth={d_prs:.4} m vs unpressed={d_unp:.4} m"
            );

            // --- 3. Shrinkage (0.85) shrinks simulated panel width cleanly ---
            let mut sh_panel = rect_spec("shrink", 0.30, 0.20, 50.0, 0, "cotton_poplin");
            sh_panel.shrinkage_warp = 0.85;
            sh_panel.shrinkage_weft = 1.0;
            let mut m_sh = mesh_panel(&sh_panel).unwrap();
            for (i, &[u, v]) in m_sh.uv.iter().enumerate() {
                m_sh.pos_3d[i] = [u, v, 0.0];
            }
            let mut s_sh =
                GarmentSolver::from_panels(&[m_sh], &fabs, CompiledSeams::default()).unwrap();
            s_sh.params.enable_body_collision = 0;
            s_sh.params.enable_self_collision = 0;
            s_sh.params.gravity = [0.0, 0.0, 0.0];
            s_sh.params.damping = 0.15;
            run_frames_paradigm(&mut s_sh, paradigm, 35);
            let x_min = s_sh.pos.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            let x_max = s_sh.pos.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
            let width_ratio = (x_max - x_min) / 0.30;
            assert!(
                (0.81..=0.89).contains(&width_ratio),
                "[{paradigm:?}] Shrinkage 0.85 width ratio out of bounds: {width_ratio:.3}"
            );

            // --- 4. SteamZoneSpec locally shrinks around center_uv ---
            let st_panel = rect_spec("steam_p", 0.30, 0.20, 50.0, 0, "cotton_poplin");
            let mut m_st = mesh_panel(&st_panel).unwrap();
            for (i, &[u, v]) in m_st.uv.iter().enumerate() {
                m_st.pos_3d[i] = [u, v, 0.0];
            }
            let mut s_st =
                GarmentSolver::from_panels(&[m_st], &fabs, CompiledSeams::default()).unwrap();
            s_st.params.enable_body_collision = 0;
            s_st.params.enable_self_collision = 0;
            s_st.params.gravity = [0.0, 0.0, 0.0];
            s_st.params.damping = 0.15;
            let tri_area_2d = |pos: &[[f32; 3]], tri: [u32; 3]| -> f32 {
                let p0 = pos[tri[0] as usize];
                let p1 = pos[tri[1] as usize];
                let p2 = pos[tri[2] as usize];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
            };
            let inner_tris: Vec<[u32; 3]> = s_st
                .tri_constraints
                .items
                .iter()
                .filter(|tc| {
                    let u0 = s_st.uv[tc.v[0] as usize];
                    let u1 = s_st.uv[tc.v[1] as usize];
                    let u2 = s_st.uv[tc.v[2] as usize];
                    let cu = (u0[0] + u1[0] + u2[0]) / 3.0;
                    let cv = (u0[1] + u1[1] + u2[1]) / 3.0;
                    (cu - 0.15).hypot(cv - 0.10) < 0.08
                })
                .map(|tc| tc.v)
                .collect();
            let area_before: f32 = inner_tris.iter().map(|&t| tri_area_2d(&s_st.pos, t)).sum();
            let affected = s_st
                .apply_steam_zones(&[SteamZoneSpec {
                    id: "st1".into(),
                    panel_id: "steam_p".into(),
                    center_uv: [0.15, 0.10],
                    radius_mm: 120.0,
                    shrinkage: 0.80,
                    hardness: 0.6,
                }])
                .unwrap();
            assert!(affected > 0);
            run_frames_paradigm(&mut s_st, paradigm, 30);
            let area_after: f32 = inner_tris.iter().map(|&t| tri_area_2d(&s_st.pos, t)).sum();
            let area_ratio = area_after / area_before.max(1e-8);
            let st_width = s_st.pos.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max)
                - s_st.pos.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
            eprintln!(
                "[SteamZone {paradigm:?}] affected={affected}, inner_tris={}, area_ratio={area_ratio:.4}, st_width={st_width:.4}",
                inner_tris.len()
            );
            assert!(
                area_ratio < 0.80,
                "[{paradigm:?}] SteamZoneSpec did not shrink steamed interior area: area_ratio={area_ratio:.4}, st_width={st_width:.4}"
            );

            // --- 5. Solidify angle strength updates rest_angle toward bent pose ---
            let mut sol_panel = rect_spec("solid_p", 0.20, 0.20, 50.0, 0, "cotton_poplin");
            sol_panel.solidify_angle_strength = 0.9;
            let mut m_sol = mesh_panel(&sol_panel).unwrap();
            for (i, &[u, v]) in m_sol.uv.iter().enumerate() {
                let z = if v > 0.10 { (v - 0.10) * 0.8 } else { 0.0 };
                m_sol.pos_3d[i] = [u, v, z];
            }
            let mut s_sol =
                GarmentSolver::from_panels(&[m_sol], &fabs, CompiledSeams::default()).unwrap();
            s_sol.params.enable_body_collision = 0;
            s_sol.params.enable_self_collision = 0;
            s_sol.params.gravity = [0.0, 0.0, 0.0];
            run_frames_paradigm(&mut s_sol, paradigm, 10);
            let max_rest_ang = s_sol
                .bend_constraints
                .items
                .iter()
                .map(|b| b.rest_angle.abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_rest_ang > 0.10,
                "[{paradigm:?}] solidify_angle_strength did not update bend rest angles: max={max_rest_ang:.4} rad"
            );

            // --- 6. SeamTape reduces edge elongation under tension ---
            let tp_panel = rect_spec("taped_p", 0.24, 0.12, 40.0, 0, "soft_jersey");
            let mut m_tp = mesh_panel(&tp_panel).unwrap();
            for (i, &[u, v]) in m_tp.uv.iter().enumerate() {
                m_tp.pos_3d[i] = [u, v, 0.0];
            }
            let tp_offsets = make_offsets(&[m_tp.clone()]);
            let tp_pmap = HashMap::from([("taped_p".into(), tp_panel)]);
            let tape = SeamTapeSpec {
                id: "tape_top".into(),
                panel_id: "taped_p".into(),
                edge_name: "top".into(),
                stretch_scale: 1.0,
                width_mm: 10.0,
            };
            let mut c_taped = CompiledSeams::default();
            compile_md_core_trims(
                &tp_offsets,
                Some(&tp_pmap),
                &[],
                &[],
                &[],
                &[tape],
                &mut c_taped,
            )
            .unwrap();
            let mut s_untaped =
                GarmentSolver::from_panels(&[m_tp.clone()], &fabs, CompiledSeams::default())
                    .unwrap();
            let mut s_taped =
                GarmentSolver::from_panels(&[m_tp.clone()], &fabs, c_taped).unwrap();
            for s in [&mut s_untaped, &mut s_taped] {
                for (i, &[u, _]) in m_tp.uv.iter().enumerate() {
                    if u <= 0.005 {
                        s.inv_mass[i] = 0.0;
                    }
                }
                s.params.enable_body_collision = 0;
                s.params.enable_self_collision = 0;
                s.params.gravity = [30.0, 0.0, 0.0];
                s.params.damping = 0.15;
            }
            run_frames_paradigm(&mut s_untaped, paradigm, 25);
            run_frames_paradigm(&mut s_taped, paradigm, 25);

            let top_len = |s: &GarmentSolver| -> f32 {
                let mut xs: Vec<f32> = m_tp
                    .uv
                    .iter()
                    .enumerate()
                    .filter(|&(_, &[_, v])| v >= 0.115)
                    .map(|(i, _)| s.pos[i][0])
                    .collect();
                xs.sort_by(f32::total_cmp);
                xs.last().copied().unwrap_or(0.0) - xs.first().copied().unwrap_or(0.0)
            };
            let len_untaped = top_len(&s_untaped);
            let len_taped = top_len(&s_taped);
            assert!(
                len_taped < len_untaped - 0.003,
                "[{paradigm:?}] SeamTape did not resist edge elongation: taped={len_taped:.4} m vs untaped={len_untaped:.4} m"
            );

            // --- 7. Custom .obj Avatar Collision (<= 0.5 mm penetration) ---
            let obj_cube = "\
v -0.20 0.00 -0.20
v  0.20 0.00 -0.20
v  0.20 0.00  0.20
v -0.20 0.00  0.20
v -0.20 0.40 -0.20
v  0.20 0.40 -0.20
v  0.20 0.40  0.20
v -0.20 0.40  0.20
f 1 2 3
f 1 3 4
f 5 8 7
f 5 7 6
f 1 5 6
f 1 6 2
f 2 6 7
f 2 7 3
f 3 7 8
f 3 8 4
f 4 8 5
f 4 5 1
";
            let (av_verts, av_tris) = garment_arrange::parse_obj_avatar(obj_cube).unwrap();
            let avatar = AvatarSpec {
                custom_mesh_verts: av_verts,
                custom_mesh_tris: av_tris,
                auto_fit_bv_from_mesh: true,
                ..AvatarSpec::default()
            };
            let bvs = garment_arrange::fit_bounding_volumes_from_avatar_spec(&avatar, &[]).unwrap();
            assert!(!bvs.is_empty());

            let cloth = rect_spec("drape_obj", 0.24, 0.24, 40.0, 0, "cotton_poplin");
            let mut m_c = mesh_panel(&cloth).unwrap();
            for (i, &[u, v]) in m_c.uv.iter().enumerate() {
                m_c.pos_3d[i] = [u - 0.12, 0.43, v - 0.12];
            }
            let mut s_obj =
                GarmentSolver::from_panels(&[m_c], &fabs, CompiledSeams::default()).unwrap();
            s_obj.set_avatar_spec(&avatar).unwrap();
            s_obj.params.enable_body_collision = 1;
            s_obj.params.enable_self_collision = 0;
            s_obj.params.substeps = 4;
            s_obj.config_v3.contact_mode = garment_ir::ContactBarrierMode::BarrierFreeCcd;

            let diag = run_frames_paradigm(&mut s_obj, paradigm, 25);
            let min_cloth_y = s_obj
                .pos
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min);
            assert!(
                diag.max_penetration_mm <= 0.5 && min_cloth_y >= 0.399,
                "[{paradigm:?}] Custom OBJ avatar penetration too high: max_pen={:.4} mm, min_y={:.4} m",
                diag.max_penetration_mm,
                min_cloth_y
            );
        }
    }
}
