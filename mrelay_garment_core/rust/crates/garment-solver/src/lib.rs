pub mod cuda_backend;
pub mod kernels_cpu;
pub mod lbvh;
pub mod math;

use cuda_backend::ComputeBackendKind;
use garment_ir::{
    AttachConstraintPod, BendConstraintPod, ButtonConstraintPod, DiagnosticsPod, FabricPhysicsV2,
    PressureZoneSpec, SeamConstraintPod, SolverParamsPod, TriCraftPod, TriStvkConstraintPod,
};
use garment_mesh::PanelMesh;
use garment_seam::{ColoredConstraints, CompiledSeams, color_constraints};
use kernels_cpu::{
    apply_pressure_and_volume_constraints, apply_solidify_shape_retention,
    compute_bend_buckling_deltas, compute_pressure_zone_volume, compute_seam_deltas,
    compute_tri_stvk_deltas, project_attach, project_bend_buckling, project_button, project_seam,
    project_tri_stvk, resolve_body_collisions, resolve_self_collisions_layer_shock,
    signed_dihedral_angle,
};
use lbvh::{Aabb, MortonLbvh};
use math::{add, norm, scale, sub};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use thiserror::Error;

const PAR_BATCH_THRESHOLD: usize = 64;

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

/// Complete high-performance Vellum + CLO 3D Cloth Solver state.
pub struct GarmentSolver {
    pub backend: ComputeBackendKind,
    pub pos: Vec<[f32; 3]>,
    pub prev_pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub inv_mass: Vec<f32>,
    pub coll_radius: Vec<f32>,
    pub layers: Vec<i32>,
    pub panel_ids: Vec<u32>,
    pub panel_name_to_id: HashMap<String, u32>,
    pub triangles: Vec<[u32; 3]>,
    pub unique_edges: Vec<[u32; 2]>,
    pub tri_craft: Vec<TriCraftPod>,
    pub solidify_rest_pos: Vec<[f32; 3]>,
    pub tri_constraints: ColoredConstraints<TriStvkConstraintPod>,
    pub bend_constraints: ColoredConstraints<BendConstraintPod>,
    pub seam_constraints: ColoredConstraints<SeamConstraintPod>,
    pub button_constraints: Vec<ButtonConstraintPod>,
    pub attach_constraints: Vec<AttachConstraintPod>,
    pub pressure_zones: Vec<PressureZoneSpec>,
    pub pressure_zone_rest_volumes: Vec<f32>,
    pub weld_pairs: Vec<(u32, u32)>,
    pub welded: bool,
    pub steam_zones_applied: u32,
    pub body_verts: Vec<[f32; 3]>,
    pub body_tris: Vec<[u32; 3]>,
    body_bvh: MortonLbvh,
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

/// Extract dihedral bending constraints for all interior shared edges of a triangle mesh.
fn build_interior_bends(
    tris: &[[u32; 3]],
    uv: &[[f32; 2]],
    pos: &[[f32; 3]],
    fabric: &FabricPhysicsV2,
    bend_scales: &[f32],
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
    for ((e0, e1), adj) in edge_map {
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
        let mut coll_radius: Vec<f32> = Vec::new();
        let mut layers: Vec<i32> = Vec::new();
        let mut panel_ids: Vec<u32> = Vec::new();
        let mut panel_name_to_id: HashMap<String, u32> = HashMap::new();
        let mut all_tris: Vec<[u32; 3]> = Vec::new();
        let mut tri_craft: Vec<TriCraftPod> = Vec::new();
        let mut tri_pods: Vec<TriStvkConstraintPod> = Vec::new();
        let mut bend_pods: Vec<BendConstraintPod> = compiled_seams.seam_fold_bends;

        for (panel_idx, panel) in panels.iter().enumerate() {
            panel_name_to_id.insert(panel.panel_id.clone(), panel_idx as u32);
            let fabric = fabrics.get(&panel.fabric).cloned().unwrap_or_default();
            let v_off = pos.len() as u32;
            let n_v = panel.pos_3d.len();
            let mut v_mass = vec![0.0_f32; n_v];
            let mut bend_scales = vec![1.0_f32; panel.triangles.len()];

            for (ti, &[a, b, c]) in panel.triangles.iter().enumerate() {
                let zm = panel.tri_zone_mods.get(ti).cloned().unwrap_or_default();
                let solid = zm.solidify_strength.clamp(0.0, 1.0);
                // Solidify stiffens local bending up to 8x to preserve sculptural creases/collars
                bend_scales[ti] = zm.bend_scale * (1.0 + 7.0 * solid);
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
                    zm.stretch_scale * (1.0 + solid),
                    zm.shrinkage_warp,
                    zm.shrinkage_weft,
                ) {
                    pod.v = g_tri;
                    let tri_mass = pod.rest_area * (fabric.density_gsm * 1e-3);
                    v_mass[a as usize] += tri_mass / 3.0;
                    v_mass[b as usize] += tri_mass / 3.0;
                    v_mass[c as usize] += tri_mass / 3.0;
                    tri_pods.push(pod);
                }
            }

            for i in 0..n_v {
                let p = panel.pos_3d[i];
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(SolverError::NonFinitePosition(pos.len()));
                }
                pos.push(p);
                uv.push(panel.uv[i]);
                vert_mass.push(v_mass[i].max(1e-6));
                coll_radius.push((fabric.thickness_collision_mm * 0.5e-3).max(2e-4));
                layers.push(panel.layer);
                panel_ids.push(panel_idx as u32);
            }

            let panel_bends = build_interior_bends(
                &panel.triangles,
                &panel.uv,
                &panel.pos_3d,
                &fabric,
                &bend_scales,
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
        let inv_mass: Vec<f32> = vert_mass.into_iter().map(|m| 1.0 / m.max(1e-6)).collect();

        let n_total = pos.len();
        let unique_edges = extract_unique_edges(&all_tris);
        let tri_constraints = color_constraints(tri_pods, |c| vec![c.v[0], c.v[1], c.v[2]]);
        let bend_constraints = color_constraints(bend_pods, |c| vec![c.v[0], c.v[1], c.v[2], c.v[3]]);
        let seam_constraints =
            color_constraints(compiled_seams.seam_constraints, |c| vec![c.v_a, c.v_b]);

        Ok(Self {
            backend: ComputeBackendKind::CpuRayon,
            prev_pos: pos.clone(),
            solidify_rest_pos: pos.clone(),
            vel: vec![[0.0; 3]; n_total],
            pos,
            uv,
            inv_mass,
            coll_radius,
            layers,
            panel_ids,
            panel_name_to_id,
            triangles: all_tris,
            unique_edges,
            tri_craft,
            tri_constraints,
            bend_constraints,
            seam_constraints,
            button_constraints: compiled_seams.button_constraints,
            attach_constraints: Vec::new(),
            pressure_zones: Vec::new(),
            pressure_zone_rest_volumes: Vec::new(),
            weld_pairs: compiled_seams.weld_pairs,
            welded: false,
            steam_zones_applied: 0,
            body_verts: Vec::new(),
            body_tris: Vec::new(),
            body_bvh: MortonLbvh::default(),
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
        let mut edge_adj: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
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
                                if let Some([d0, d1, d2, d3]) = compute_bend_buckling_deltas(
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
                                ) {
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
                                project_bend_buckling(bc, &mut self.pos, &self.inv_mass, h);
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

                    // 6. MD Solidify sculptural shape retention
                    apply_solidify_shape_retention(
                        &mut self.pos,
                        &self.solidify_rest_pos,
                        &self.inv_mass,
                        &self.triangles,
                        &self.tri_craft,
                        &self.panel_ids,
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
                        &self.coll_radius,
                        &self.layers,
                        &self.triangles,
                        &self.unique_edges,
                        &local_params,
                    );
                    layer_inversions = inv_l;
                    overflow_cnt += s_ovf;
                }

                // Polish passes: re-enforce seam/elastic/button/attach after collision resolution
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

        Ok(diag)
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
            }],
            side_n: vec![garment_ir::EdgeRef {
                panel: "right".into(),
                edge: "left".into(),
                t0: 0.0,
                t1: 1.0,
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
}
