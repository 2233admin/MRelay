use garment_arrange::{arrange_panel, fit_bounding_volumes, layer_clone_panel};
use garment_ir::{
    ArrangeSpecV2, DiagnosticIssue, DiagnosticReport, DiagnosticSeverity, DiagnosticSummary,
    DiagnosticsPod, ElasticSpec, FabricPhysicsV2, PanelSpecV2, PressureZoneSpec, SeamSpecV2,
    SolverParamsPod, TrimSpec, calibrated_presets,
};
use garment_mesh::{PanelMesh, mesh_panel, mesh_panels_parallel};
use garment_pattern::{
    BodyMeasurementsRust, GradingRules, PleatKind, SpreadMode, add_edge_dart, add_seam_allowance,
    clone_symmetric_pattern, cut_panel_by_line, draft_patch_pocket_rust, draft_set_in_sleeve_rust,
    export_panels_to_aama_dxf, extract_panels_from_obj_uv, flatten_3d_patch_lscm_arap,
    generate_pleats, grade_panel_by_rules, import_panels_from_aama_dxf, merge_panels_along_edge,
    offset_as_internal_line, rotate_dart, round_corner_fillet, slash_and_spread,
    true_edge_to_length, unfold_panel_along_edge, walk_edge_length,
};
use garment_seam::{GarmentPanelOffsets, compile_seams_elastics_and_trims};
use garment_solver::GarmentSolver;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::panic::catch_unwind;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GarmentStatus {
    Ok = 0,
    NullPtr = 1,
    InvalidUtf8 = 2,
    JsonParse = 3,
    MeshError = 4,
    SeamError = 5,
    ArrangeError = 6,
    SolverError = 7,
    BufferTooSmall = 8,
    NonFiniteInput = 9,
    PatternError = 10,
    PanicCaught = 99,
}

#[derive(Debug, Deserialize)]
pub struct PipelineRequest {
    #[serde(default)]
    pub fabrics: HashMap<String, FabricPhysicsV2>,
    pub panels: Vec<PanelSpecV2>,
    #[serde(default)]
    pub seams: Vec<SeamSpecV2>,
    #[serde(default)]
    pub elastics: Vec<ElasticSpec>,
    #[serde(default)]
    pub trims: Vec<TrimSpec>,
    #[serde(default)]
    pub pressure_zones: Vec<PressureZoneSpec>,
    #[serde(default)]
    pub avatar_verts: Vec<[f32; 3]>,
    #[serde(default)]
    pub avatar_tris: Vec<[u32; 3]>,
    #[serde(default)]
    pub pinned_vertices: Vec<usize>,
    #[serde(default)]
    pub frames: usize,
    #[serde(default)]
    pub two_stage_weld: bool,
    #[serde(default)]
    pub solver_params: Option<SolverParamsPodSerde>,
}

#[derive(Debug, Deserialize)]
pub struct SolverParamsPodSerde {
    pub dt: Option<f32>,
    pub substeps: Option<u32>,
    pub gs_iters: Option<u32>,
    pub jacobi_iters: Option<u32>,
    pub post_collision_passes: Option<u32>,
    pub polish_passes: Option<u32>,
    pub layer_shock: Option<f32>,
    pub damping: Option<f32>,
    pub gravity: Option<[f32; 3]>,
    pub deflate_offset_m: Option<f32>,
    pub enable_self_collision: Option<bool>,
    pub enable_body_collision: Option<bool>,
    pub max_contacts_per_vert: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct PipelineResponse {
    pub positions_3d: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub panel_vertex_offsets: HashMap<String, u32>,
    pub panel_meshes: Vec<PanelMesh>,
    pub diagnostics: DiagnosticsResponse,
    pub report: DiagnosticReport,
}

#[derive(Debug, Serialize)]
pub struct DiagnosticsResponse {
    pub max_penetration_mm: f32,
    pub penetrating_verts: u32,
    pub max_seam_gap_mm: f32,
    pub layer_inversions: u32,
    pub max_strain_pct: f32,
    pub mean_stress_kpa: f32,
    pub max_stress_kpa: f32,
    pub fit_tight_ratio: f32,
    pub contact_overflow_count: u32,
    pub multipass_retries: u32,
    pub solve_time_ms: f32,
    pub active_backend: &'static str,
}

fn diag_to_response(d: &DiagnosticsPod) -> DiagnosticsResponse {
    DiagnosticsResponse {
        max_penetration_mm: d.max_penetration_mm,
        penetrating_verts: d.penetrating_verts,
        max_seam_gap_mm: d.max_seam_gap_mm,
        layer_inversions: d.layer_inversions,
        max_strain_pct: d.max_strain_pct,
        mean_stress_kpa: d.mean_stress_kpa,
        max_stress_kpa: d.max_stress_kpa,
        fit_tight_ratio: d.fit_tight_ratio,
        contact_overflow_count: d.contact_overflow_count,
        multipass_retries: d.multipass_retries,
        solve_time_ms: d.solve_time_ms,
        active_backend: if d.active_backend == 1 {
            "cuda"
        } else {
            "cpu_rayon"
        },
    }
}

fn apply_solver_params(sp: Option<SolverParamsPodSerde>) -> SolverParamsPod {
    let mut params = SolverParamsPod::default();
    if let Some(sp) = sp {
        if let Some(v) = sp.dt {
            params.dt = v;
        }
        if let Some(v) = sp.substeps {
            params.substeps = v;
        }
        if let Some(v) = sp.gs_iters {
            params.gs_iters = v;
        }
        if let Some(v) = sp.jacobi_iters {
            params.jacobi_iters = v;
        }
        if let Some(v) = sp.post_collision_passes {
            params.post_collision_passes = v;
        }
        if let Some(v) = sp.polish_passes {
            params.polish_passes = v;
        }
        if let Some(v) = sp.layer_shock {
            params.layer_shock = v;
        }
        if let Some(v) = sp.damping {
            params.damping = v;
        }
        if let Some(v) = sp.gravity {
            params.gravity = v;
        }
        if let Some(v) = sp.deflate_offset_m {
            params.deflate_offset_m = v;
        }
        if let Some(v) = sp.enable_self_collision {
            params.enable_self_collision = u32::from(v);
        }
        if let Some(v) = sp.enable_body_collision {
            params.enable_body_collision = u32::from(v);
        }
        if let Some(v) = sp.max_contacts_per_vert {
            params.max_contacts_per_vert = v;
        }
    }
    params
}

fn write_json_out(
    json: &str,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> GarmentStatus {
    let bytes = json.as_bytes();
    if !out_len.is_null() {
        // SAFETY: caller provides valid writable pointer or null.
        unsafe {
            *out_len = bytes.len();
        }
    }
    if out_buf.is_null() || out_cap < bytes.len() {
        return GarmentStatus::BufferTooSmall;
    }
    // SAFETY: caller guarantees `out_buf` has at least `out_cap >= bytes.len()` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    }
    GarmentStatus::Ok
}

/// Persistent stateful solver session handle exposed over C-ABI for zero-copy NumPy/Warp inspection.
pub struct GarmentSolverHandle {
    pub solver: GarmentSolver,
    pub panel_vertex_offsets: HashMap<String, u32>,
    pub panel_meshes: Vec<PanelMesh>,
    pub base_params: SolverParamsPod,
    pub seam_count: usize,
}

fn build_solver_session(
    req: PipelineRequest,
) -> Result<
    (
        GarmentSolverHandle,
        usize,
        bool,
    ),
    (GarmentStatus, String),
> {
    let mut fabrics: HashMap<String, FabricPhysicsV2> = calibrated_presets()
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();
    for (k, v) in req.fabrics {
        v.validate()
            .map_err(|e| (GarmentStatus::JsonParse, e.to_string()))?;
        fabrics.insert(k, v);
    }

    let bvs = if req.avatar_verts.len() >= 8 {
        fit_bounding_volumes(&req.avatar_verts)
            .map_err(|e| (GarmentStatus::ArrangeError, e.to_string()))?
    } else {
        HashMap::new()
    };

    // Mesh all non-LayerClone panels in parallel via Rayon
    let non_clone_indices: Vec<usize> = req
        .panels
        .iter()
        .enumerate()
        .filter(|(_, s)| !matches!(s.arrange, Some(ArrangeSpecV2::LayerClone { .. })))
        .map(|(i, _)| i)
        .collect();
    let non_clone_specs: Vec<PanelSpecV2> = non_clone_indices
        .iter()
        .map(|&i| req.panels[i].clone())
        .collect();
    let parallel_meshed = mesh_panels_parallel(&non_clone_specs)
        .map_err(|e| (GarmentStatus::MeshError, e.to_string()))?;
    let mut premeshed: HashMap<usize, PanelMesh> = non_clone_indices
        .into_iter()
        .zip(parallel_meshed)
        .collect();

    let mut panel_meshes: Vec<PanelMesh> = Vec::with_capacity(req.panels.len());
    let mut arranged_map: HashMap<String, PanelMesh> = HashMap::new();
    let mut extra_seams: Vec<SeamSpecV2> = Vec::new();

    for (idx, spec) in req.panels.iter().enumerate() {
        let mut pm = match spec.arrange.as_ref() {
            Some(ArrangeSpecV2::LayerClone {
                source_panel,
                mode,
                turned_seam,
            }) => {
                let src = arranged_map.get(source_panel).ok_or_else(|| {
                    (
                        GarmentStatus::ArrangeError,
                        format!("LayerClone source panel '{source_panel}' not found"),
                    )
                })?;
                let fab = fabrics.get(&spec.fabric).cloned().unwrap_or_default();
                let off_m = (fab.thickness_collision_mm * 2e-3).max(0.004);
                let (cloned, c_seams) =
                    layer_clone_panel(src, &spec.id, *mode, off_m, *turned_seam);
                extra_seams.extend(c_seams);
                cloned
            }
            _ => premeshed
                .remove(&idx)
                .ok_or_else(|| (GarmentStatus::MeshError, "missing premeshed panel".into()))?,
        };

        if let Some(arr) = &spec.arrange
            && !matches!(arr, ArrangeSpecV2::LayerClone { .. })
        {
            let fab = fabrics.get(&spec.fabric).cloned().unwrap_or_default();
            let def_off = (fab.thickness_collision_mm * 2e-3).max(0.003);
            arrange_panel(&mut pm, arr, &bvs, &arranged_map, def_off)
                .map_err(|e| (GarmentStatus::ArrangeError, e.to_string()))?;
        }
        arranged_map.insert(pm.panel_id.clone(), pm.clone());
        panel_meshes.push(pm);
    }

    let mut offsets = GarmentPanelOffsets {
        panel_vertex_offsets: HashMap::new(),
        panel_meshes: HashMap::new(),
    };
    let mut cursor = 0u32;
    for pm in &panel_meshes {
        offsets
            .panel_vertex_offsets
            .insert(pm.panel_id.clone(), cursor);
        offsets.panel_meshes.insert(pm.panel_id.clone(), pm.clone());
        cursor += pm.pos_3d.len() as u32;
    }

    let mut all_seams = req.seams;
    all_seams.extend(extra_seams);
    let seam_count = all_seams.len();
    let compiled_seams =
        compile_seams_elastics_and_trims(&all_seams, &req.elastics, &req.trims, &offsets)
            .map_err(|e| (GarmentStatus::SeamError, e.to_string()))?;

    let mut solver = GarmentSolver::from_panels(&panel_meshes, &fabrics, compiled_seams)
        .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    if !req.avatar_verts.is_empty() && !req.avatar_tris.is_empty() {
        solver.set_body_collider(req.avatar_verts, req.avatar_tris);
    }
    for &pin in &req.pinned_vertices {
        solver.pin_vertex(pin);
    }
    if !req.pressure_zones.is_empty() {
        solver
            .set_pressure_zones(req.pressure_zones)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    }

    let base_params = apply_solver_params(req.solver_params);
    let handle = GarmentSolverHandle {
        solver,
        panel_vertex_offsets: offsets.panel_vertex_offsets,
        panel_meshes,
        base_params,
        seam_count,
    };
    Ok((handle, req.frames, req.two_stage_weld))
}

pub fn run_pipeline_rust(req: PipelineRequest) -> Result<PipelineResponse, (GarmentStatus, String)> {
    let (mut handle, total_frames, two_stage_weld) = build_solver_session(req)?;
    let params = handle.base_params;
    let mut last_diag = DiagnosticsPod::default();

    if two_stage_weld && total_frames >= 2 {
        let stage1 = (total_frames / 3).max(1);
        for f in 0..stage1 {
            let mut p1 = params;
            p1.weld_stage = 0;
            p1.inflate_progress = (f + 1) as f32 / (stage1 as f32);
            last_diag = handle
                .solver
                .step(&p1)
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        }
        handle.solver.weld_seams_and_add_bend(0.015, 0.015);
        for _ in stage1..total_frames {
            let mut p2 = params;
            p2.weld_stage = 1;
            p2.inflate_progress = 1.0;
            last_diag = handle
                .solver
                .step(&p2)
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        }
    } else {
        for f in 0..total_frames {
            let mut pf = params;
            pf.inflate_progress = if total_frames > 0 {
                (f + 1) as f32 / (total_frames as f32)
            } else {
                1.0
            };
            last_diag = handle
                .solver
                .step(&pf)
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        }
    }

    let mut issues: Vec<DiagnosticIssue> = Vec::new();
    if last_diag.penetrating_verts > 0 && last_diag.max_penetration_mm > 0.5 {
        issues.push(DiagnosticIssue {
            stage: "solve_3d".into(),
            object: "garment".into(),
            code: "BODY_PENETRATION".into(),
            severity: DiagnosticSeverity::Error,
            count: last_diag.penetrating_verts as usize,
            metric: last_diag.max_penetration_mm as f64,
            threshold: 0.5,
            fix_operator: "set_place".into(),
            fix_hint: "Increase BV radial offset_mm or enable Inflate Collisions deflate_offset_m >= 0.008".into(),
        });
    }
    if last_diag.layer_inversions > 0 {
        issues.push(DiagnosticIssue {
            stage: "solve_3d".into(),
            object: "layers".into(),
            code: "LAYER_INVERSION".into(),
            severity: DiagnosticSeverity::Error,
            count: last_diag.layer_inversions as usize,
            metric: last_diag.layer_inversions as f64,
            threshold: 0.0,
            fix_operator: "set_layer".into(),
            fix_hint: "Increase layer_shock or post_collision_passes = stacked_layers + 2".into(),
        });
    }
    if last_diag.contact_overflow_count > 0 {
        issues.push(DiagnosticIssue {
            stage: "solve_3d".into(),
            object: "broadphase".into(),
            code: "CONTACT_BUFFER_OVERFLOW".into(),
            severity: DiagnosticSeverity::Error,
            count: last_diag.contact_overflow_count as usize,
            metric: last_diag.contact_overflow_count as f64,
            threshold: 0.0,
            fix_operator: "increase_contact_capacity".into(),
            fix_hint: "Increase max_contacts_per_vert to eliminate dropped contacts".into(),
        });
    }
    if last_diag.max_seam_gap_mm > 2.0 && total_frames > 0 {
        issues.push(DiagnosticIssue {
            stage: "solve_3d".into(),
            object: "seams".into(),
            code: "SEAM_GAP_EXCESSIVE".into(),
            severity: DiagnosticSeverity::Warning,
            count: 1,
            metric: last_diag.max_seam_gap_mm as f64,
            threshold: 2.0,
            fix_operator: "set_seam".into(),
            fix_hint: "Lower seam compliance, verify reverse flag, or increase stage-1 zero-gravity drape frames".into(),
        });
    }

    let summary = DiagnosticSummary {
        panel_count: handle.panel_meshes.len(),
        vertex_count: handle.solver.pos.len(),
        triangle_count: handle.solver.triangles.len(),
        seam_count: handle.seam_count,
        max_penetration_mm: last_diag.max_penetration_mm as f64,
        max_seam_gap_mm: last_diag.max_seam_gap_mm as f64,
        max_strain_pct: last_diag.max_strain_pct as f64,
        mean_stress_kpa: last_diag.mean_stress_kpa as f64,
        layer_inversions: last_diag.layer_inversions as usize,
        contact_overflow_count: last_diag.contact_overflow_count as usize,
    };
    let report = DiagnosticReport::new(summary, issues);

    Ok(PipelineResponse {
        positions_3d: handle.solver.pos,
        triangles: handle.solver.triangles,
        panel_vertex_offsets: handle.panel_vertex_offsets,
        panel_meshes: handle.panel_meshes,
        diagnostics: diag_to_response(&last_diag),
        report,
    })
}

/// Tagged Marvelous Designer 2D Pattern CAD & Flattening request dispatched over `mrelay_pattern_op_json`.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatternOpRequest {
    WalkEdge {
        panel_a: PanelSpecV2,
        edge_a: String,
        panel_b: PanelSpecV2,
        edge_b: String,
    },
    TrueEdge {
        panel: PanelSpecV2,
        edge_name: String,
        target_length_m: f32,
    },
    RoundCorner {
        panel: PanelSpecV2,
        vertex_idx: usize,
        radius_m: f32,
        #[serde(default = "default_fillet_segs")]
        segments: usize,
    },
    OffsetInternalLine {
        panel: PanelSpecV2,
        line_name: String,
        offset_m: f32,
        #[serde(default)]
        fold_angle_deg: Option<f32>,
        #[serde(default)]
        fold_strength: f32,
    },
    AddSeamAllowance {
        panel: PanelSpecV2,
        allowance_m: f32,
    },
    CutAndSew {
        panel: PanelSpecV2,
        cut_p0: [f32; 2],
        cut_p1: [f32; 2],
        new_id_a: String,
        new_id_b: String,
        seam_id: String,
        #[serde(default = "default_true_ffi")]
        sew: bool,
    },
    MergePanels {
        panel_a: PanelSpecV2,
        edge_a: String,
        panel_b: PanelSpecV2,
        edge_b: String,
        merged_id: String,
    },
    Unfold {
        panel: PanelSpecV2,
        fold_edge_name: String,
        new_id: String,
    },
    SymmetricClone {
        panel: PanelSpecV2,
        new_id: String,
        #[serde(default)]
        mirror_axis_x: Option<f32>,
    },
    AddEdgeDart {
        panel: PanelSpecV2,
        edge_name: String,
        center_u: f32,
        dart_width_m: f32,
        dart_depth_m: f32,
        dart_name: String,
    },
    RotateDart {
        panel: PanelSpecV2,
        dart_leg_a: String,
        dart_leg_b: String,
        pivot_xy: [f32; 2],
        target_edge_name: String,
        target_u: f32,
    },
    SlashAndSpread {
        panel: PanelSpecV2,
        slash_edge_name: String,
        slash_u: f32,
        hinge_xy: [f32; 2],
        amount: f32,
        mode: SpreadMode,
    },
    GeneratePleats {
        panel_id: String,
        finished_width_m: f32,
        height_m: f32,
        pleat_count: usize,
        pleat_depth_m: f32,
        kind: PleatKind,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        #[serde(default = "default_pd")]
        pd_mm: f32,
    },
    GradePanel {
        panel: PanelSpecV2,
        size_steps: f32,
        #[serde(default)]
        rules: GradingRules,
    },
    #[serde(rename = "flatten_3d_patch")]
    Flatten3DPatch {
        panel_id: String,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        verts_3d: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        #[serde(default = "default_pd")]
        pd_mm: f32,
        #[serde(default = "default_arap_iters")]
        arap_iters: usize,
    },
    ExportAamaDxf {
        panels: Vec<PanelSpecV2>,
    },
    ImportAamaDxf {
        dxf_text: String,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        #[serde(default = "default_pd")]
        pd_mm: f32,
    },
    ExtractObjUv {
        obj_text: String,
        #[serde(default = "default_uv_scale")]
        uv_scale_m: f32,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        #[serde(default = "default_pd")]
        pd_mm: f32,
    },
    DraftSetInSleeve {
        panel_id: String,
        #[serde(default)]
        measurements: BodyMeasurementsRust,
        #[serde(default = "default_sleeve_ease")]
        ease_m: f32,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        #[serde(default)]
        layer: i32,
        #[serde(default = "default_arm_group")]
        arm_group: garment_ir::BvGroup,
        #[serde(default = "default_pd")]
        pd_mm: f32,
    },
    DraftPatchPocket {
        panel_id: String,
        width_m: f32,
        height_m: f32,
        #[serde(default = "default_fabric_name")]
        fabric: String,
        #[serde(default = "default_target_panel")]
        target_panel: String,
        #[serde(default = "default_one_layer")]
        layer: i32,
        #[serde(default = "default_pd")]
        pd_mm: f32,
    },
}

fn default_fillet_segs() -> usize {
    6
}
fn default_fabric_name() -> String {
    "cotton_poplin".into()
}
fn default_pd() -> f32 {
    25.0
}
fn default_arap_iters() -> usize {
    8
}
fn default_true_ffi() -> bool {
    true
}
fn default_uv_scale() -> f32 {
    1.0
}
fn default_sleeve_ease() -> f32 {
    0.06
}
fn default_arm_group() -> garment_ir::BvGroup {
    garment_ir::BvGroup::ArmL
}
fn default_target_panel() -> String {
    "bodice_front".into()
}
fn default_one_layer() -> i32 {
    1
}

pub fn run_pattern_op_rust(req: PatternOpRequest) -> Result<serde_json::Value, String> {
    let val = match req {
        PatternOpRequest::WalkEdge {
            panel_a,
            edge_a,
            panel_b,
            edge_b,
        } => {
            let rep = walk_edge_length(&panel_a, &edge_a, &panel_b, &edge_b)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(rep).map_err(|e| e.to_string())?
        }
        PatternOpRequest::TrueEdge {
            panel,
            edge_name,
            target_length_m,
        } => {
            let out = true_edge_to_length(&panel, &edge_name, target_length_m)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::RoundCorner {
            panel,
            vertex_idx,
            radius_m,
            segments,
        } => {
            let out = round_corner_fillet(&panel, vertex_idx, radius_m, segments)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::OffsetInternalLine {
            panel,
            line_name,
            offset_m,
            fold_angle_deg,
            fold_strength,
        } => {
            let out = offset_as_internal_line(&panel, &line_name, offset_m, fold_angle_deg, fold_strength)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::AddSeamAllowance { panel, allowance_m } => {
            let out = add_seam_allowance(&panel, allowance_m).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::CutAndSew {
            panel,
            cut_p0,
            cut_p1,
            new_id_a,
            new_id_b,
            seam_id,
            sew,
        } => {
            let out = cut_panel_by_line(&panel, cut_p0, cut_p1, &new_id_a, &new_id_b, &seam_id, sew)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::MergePanels {
            panel_a,
            edge_a,
            panel_b,
            edge_b,
            merged_id,
        } => {
            let out = merge_panels_along_edge(&panel_a, &edge_a, &panel_b, &edge_b, &merged_id)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::Unfold {
            panel,
            fold_edge_name,
            new_id,
        } => {
            let out = unfold_panel_along_edge(&panel, &fold_edge_name, &new_id)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::SymmetricClone {
            panel,
            new_id,
            mirror_axis_x,
        } => {
            let out = clone_symmetric_pattern(&panel, &new_id, mirror_axis_x)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::AddEdgeDart {
            panel,
            edge_name,
            center_u,
            dart_width_m,
            dart_depth_m,
            dart_name,
        } => {
            let (out_panel, seam) = add_edge_dart(
                &panel,
                &edge_name,
                center_u,
                dart_width_m,
                dart_depth_m,
                &dart_name,
            )
            .map_err(|e| e.to_string())?;
            serde_json::json!({ "panel": out_panel, "dart_seam": seam })
        }
        PatternOpRequest::RotateDart {
            panel,
            dart_leg_a,
            dart_leg_b,
            pivot_xy,
            target_edge_name,
            target_u,
        } => {
            let (out_panel, rotated_deg) = rotate_dart(
                &panel,
                &dart_leg_a,
                &dart_leg_b,
                pivot_xy,
                &target_edge_name,
                target_u,
            )
            .map_err(|e| e.to_string())?;
            serde_json::json!({ "panel": out_panel, "rotated_angle_deg": rotated_deg })
        }
        PatternOpRequest::SlashAndSpread {
            panel,
            slash_edge_name,
            slash_u,
            hinge_xy,
            amount,
            mode,
        } => {
            let out = slash_and_spread(&panel, &slash_edge_name, slash_u, hinge_xy, amount, mode)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::GeneratePleats {
            panel_id,
            finished_width_m,
            height_m,
            pleat_count,
            pleat_depth_m,
            kind,
            fabric,
            pd_mm,
        } => {
            let out = generate_pleats(
                &panel_id,
                finished_width_m,
                height_m,
                kind,
                pleat_count,
                pleat_depth_m,
                &fabric,
                pd_mm,
            )
            .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::GradePanel {
            panel,
            size_steps,
            rules,
        } => {
            let out =
                grade_panel_by_rules(&panel, size_steps, &rules).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::Flatten3DPatch {
            panel_id,
            fabric,
            verts_3d,
            triangles,
            pd_mm,
            arap_iters,
        } => {
            let out = flatten_3d_patch_lscm_arap(
                &panel_id,
                &fabric,
                &verts_3d,
                &triangles,
                arap_iters,
                pd_mm,
            )
            .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::ExportAamaDxf { panels } => {
            let dxf = export_panels_to_aama_dxf(&panels);
            serde_json::json!({ "dxf": dxf, "panel_count": panels.len() })
        }
        PatternOpRequest::ImportAamaDxf {
            dxf_text,
            fabric,
            pd_mm,
        } => {
            let panels = import_panels_from_aama_dxf(&dxf_text, &fabric, pd_mm)
                .map_err(|e| e.to_string())?;
            serde_json::json!({ "panels": panels })
        }
        PatternOpRequest::ExtractObjUv {
            obj_text,
            uv_scale_m,
            fabric,
            pd_mm,
        } => {
            let out = extract_panels_from_obj_uv(&obj_text, uv_scale_m, &fabric, pd_mm)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::DraftSetInSleeve {
            panel_id,
            measurements,
            ease_m,
            fabric,
            layer,
            arm_group,
            pd_mm,
        } => {
            let out = draft_set_in_sleeve_rust(
                &panel_id,
                &measurements,
                ease_m,
                &fabric,
                layer,
                arm_group,
                pd_mm,
            );
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::DraftPatchPocket {
            panel_id,
            width_m,
            height_m,
            fabric,
            target_panel,
            layer,
            pd_mm,
        } => {
            let out = draft_patch_pocket_rust(
                &panel_id,
                width_m,
                height_m,
                &fabric,
                &target_panel,
                layer,
                pd_mm,
            );
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
    };
    Ok(val)
}

static VERSION_CSTR: &[u8] = b"0.2.0-rust2024-md-cad\0";

#[unsafe(no_mangle)]
pub extern "C" fn mrelay_garment_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Zero-copy FFI guard verifying a contiguous float32 buffer contains only finite values.
///
/// # Safety
/// `ptr` must point to at least `count` readable `f32` elements if `count > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_garment_check_finite(ptr: *const f32, count: usize) -> i32 {
    if count == 0 {
        return GarmentStatus::Ok as i32;
    }
    if ptr.is_null() {
        return GarmentStatus::NullPtr as i32;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, count) };
    if slice.iter().all(|v| v.is_finite()) {
        GarmentStatus::Ok as i32
    } else {
        GarmentStatus::NonFiniteInput as i32
    }
}

/// Export all 10 calibrated FabricPhysicsV2 presets as JSON.
///
/// # Safety
/// `out_buf` must be writable for `out_cap` bytes if non-null; `out_len` must be valid or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_garment_presets_json(
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        let presets = calibrated_presets();
        match serde_json::to_string(&presets) {
            Ok(s) => write_json_out(&s, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Mesh a single PanelSpecV2 JSON into a headless PanelMesh JSON.
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_garment_mesh_panel_json(
    spec_json: *const c_char,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if spec_json.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let Ok(s) = unsafe { CStr::from_ptr(spec_json) }.to_str() else {
            return GarmentStatus::InvalidUtf8 as i32;
        };
        let Ok(spec) = serde_json::from_str::<PanelSpecV2>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match mesh_panel(&spec) {
            Ok(mesh) => match serde_json::to_string(&mesh) {
                Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                Err(_) => GarmentStatus::JsonParse as i32,
            },
            Err(e) => {
                let err_json = serde_json::json!({"error": e.to_string()}).to_string();
                let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                GarmentStatus::MeshError as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Execute any Marvelous Designer 2D Pattern CAD / 3D-Pen Flattening / DXF / OBJ operation.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_pattern_op_json(
    req_json: *const c_char,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if req_json.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let Ok(s) = unsafe { CStr::from_ptr(req_json) }.to_str() else {
            return GarmentStatus::InvalidUtf8 as i32;
        };
        let Ok(req) = serde_json::from_str::<PatternOpRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match run_pattern_op_rust(req) {
            Ok(val) => match serde_json::to_string(&val) {
                Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                Err(_) => GarmentStatus::JsonParse as i32,
            },
            Err(msg) => {
                let err_json = serde_json::json!({"error": msg}).to_string();
                let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                GarmentStatus::PatternError as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Run the full headless Rust garment pipeline (mesh + BV arrange + M:N seam/trim compile + cloth solve + diagnostics).
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_garment_run_pipeline_json(
    req_json: *const c_char,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if req_json.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let Ok(s) = unsafe { CStr::from_ptr(req_json) }.to_str() else {
            return GarmentStatus::InvalidUtf8 as i32;
        };
        let Ok(req) = serde_json::from_str::<PipelineRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match run_pipeline_rust(req) {
            Ok(resp) => match serde_json::to_string(&resp) {
                Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                Err(_) => GarmentStatus::JsonParse as i32,
            },
            Err((status, msg)) => {
                let err_json = serde_json::json!({"error": msg}).to_string();
                let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                status as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Create a persistent zero-copy `GarmentSolverHandle` session from a `PipelineRequest` JSON.
///
/// # Safety
/// `req_json` must be valid UTF-8 C string; `out_handle` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_create(
    req_json: *const c_char,
    out_handle: *mut *mut GarmentSolverHandle,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if req_json.is_null() || out_handle.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let Ok(s) = unsafe { CStr::from_ptr(req_json) }.to_str() else {
            return GarmentStatus::InvalidUtf8 as i32;
        };
        let Ok(req) = serde_json::from_str::<PipelineRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match build_solver_session(req) {
            Ok((handle, _, _)) => {
                let meta = serde_json::json!({
                    "num_verts": handle.solver.pos.len(),
                    "num_tris": handle.solver.triangles.len(),
                    "panel_vertex_offsets": handle.panel_vertex_offsets,
                })
                .to_string();
                let boxed = Box::new(handle);
                unsafe {
                    *out_handle = Box::into_raw(boxed);
                }
                if !err_buf.is_null() && err_cap > 0 {
                    let _ = write_json_out(&meta, err_buf, err_cap, err_len);
                }
                GarmentStatus::Ok as i32
            }
            Err((status, msg)) => {
                let err_json = serde_json::json!({"error": msg}).to_string();
                let _ = write_json_out(&err_json, err_buf, err_cap, err_len);
                status as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Step a persistent `GarmentSolverHandle` forward by `frames` frames without re-serializing mesh arrays.
///
/// # Safety
/// `handle` must be a live pointer returned by `mrelay_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_step(
    handle: *mut GarmentSolverHandle,
    frames: u32,
    weld_stage: u32,
    inflate_progress: f32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if handle.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let h = unsafe { &mut *handle };
        let mut p = h.base_params;
        p.weld_stage = weld_stage;
        p.inflate_progress = inflate_progress.clamp(0.0, 1.0);
        let mut last_diag = DiagnosticsPod::default();
        for _ in 0..frames.max(1) {
            match h.solver.step(&p) {
                Ok(d) => last_diag = d,
                Err(e) => {
                    let err_json = serde_json::json!({"error": e.to_string()}).to_string();
                    let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                    return GarmentStatus::SolverError as i32;
                }
            }
        }
        let resp = diag_to_response(&last_diag);
        match serde_json::to_string(&resp) {
            Ok(s) => write_json_out(&s, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Weld seams and add cross-weld bending constraints on a live solver handle.
///
/// # Safety
/// `handle` must be a live pointer returned by `mrelay_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_weld(
    handle: *mut GarmentSolverHandle,
    tol_m: f32,
    bend_stiff: f32,
    out_added: *mut usize,
) -> i32 {
    if handle.is_null() {
        return GarmentStatus::NullPtr as i32;
    }
    let h = unsafe { &mut *handle };
    let added = h.solver.weld_seams_and_add_bend(tol_m, bend_stiff);
    if !out_added.is_null() {
        unsafe {
            *out_added = added;
        }
    }
    GarmentStatus::Ok as i32
}

/// Apply MD Steam iron relaxation on a live solver handle.
///
/// # Safety
/// `handle` must be live; `panel_id` may be null (all panels) or valid UTF-8 C string.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mrelay_solver_apply_steam(
    handle: *mut GarmentSolverHandle,
    panel_id: *const c_char,
    u: f32,
    v: f32,
    radius_m: f32,
    relax_strength: f32,
    shrink_scale: f32,
    out_affected: *mut usize,
) -> i32 {
    if handle.is_null() {
        return GarmentStatus::NullPtr as i32;
    }
    let h = unsafe { &mut *handle };
    let pid_opt = if panel_id.is_null() {
        None
    } else {
        match unsafe { CStr::from_ptr(panel_id) }.to_str() {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(_) => return GarmentStatus::InvalidUtf8 as i32,
        }
    };
    let n = h
        .solver
        .apply_steam_region(pid_opt, [u, v], radius_m, relax_strength, shrink_scale);
    if !out_affected.is_null() {
        unsafe {
            *out_affected = n;
        }
    }
    GarmentStatus::Ok as i32
}

/// Apply MD Solidify sculptural stiffening on a named panel of a live solver handle.
///
/// # Safety
/// `handle` must be live; `panel_id` must be a valid UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_apply_solidify(
    handle: *mut GarmentSolverHandle,
    panel_id: *const c_char,
    strength: f32,
    out_affected: *mut usize,
) -> i32 {
    if handle.is_null() || panel_id.is_null() {
        return GarmentStatus::NullPtr as i32;
    }
    let Ok(pid) = unsafe { CStr::from_ptr(panel_id) }.to_str() else {
        return GarmentStatus::InvalidUtf8 as i32;
    };
    let h = unsafe { &mut *handle };
    let n = h.solver.apply_solidify_panel(pid, strength);
    if !out_affected.is_null() {
        unsafe {
            *out_affected = n;
        }
    }
    GarmentStatus::Ok as i32
}

/// # Safety
/// `handle` must be a live pointer returned by `mrelay_solver_create` (or null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_num_verts(handle: *const GarmentSolverHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).solver.pos.len() }
}

/// # Safety
/// `handle` must be a live pointer returned by `mrelay_solver_create` (or null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_num_tris(handle: *const GarmentSolverHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).solver.triangles.len() }
}

/// Zero-copy read-only pointer to contiguous `[V, 3]` float32 vertex positions.
///
/// # Safety
/// `handle` must be live; returned pointer stays valid until the next topology weld or `mrelay_solver_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_positions_ptr(
    handle: *const GarmentSolverHandle,
) -> *const f32 {
    if handle.is_null() {
        return std::ptr::null();
    }
    unsafe { (*handle).solver.pos.as_ptr() as *const f32 }
}

/// Zero-copy read-only pointer to contiguous `[T, 3]` uint32 triangle indices.
///
/// # Safety
/// `handle` must be live; returned pointer stays valid until `mrelay_solver_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_triangles_ptr(
    handle: *const GarmentSolverHandle,
) -> *const u32 {
    if handle.is_null() {
        return std::ptr::null();
    }
    unsafe { (*handle).solver.triangles.as_ptr() as *const u32 }
}

/// Zero-copy read-only pointer to contiguous `[V, 2]` float32 rest UV coordinates.
///
/// # Safety
/// `handle` must be live; returned pointer stays valid until `mrelay_solver_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_uv_ptr(handle: *const GarmentSolverHandle) -> *const f32 {
    if handle.is_null() {
        return std::ptr::null();
    }
    unsafe { (*handle).solver.uv.as_ptr() as *const f32 }
}

/// Zero-copy read-only pointer to contiguous `[V]` int32 panel layer IDs.
///
/// # Safety
/// `handle` must be live; returned pointer stays valid until `mrelay_solver_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_layers_ptr(
    handle: *const GarmentSolverHandle,
) -> *const i32 {
    if handle.is_null() {
        return std::ptr::null();
    }
    unsafe { (*handle).solver.layers.as_ptr() }
}

/// Destroy a `GarmentSolverHandle` and release all Rust memory.
///
/// # Safety
/// `handle` must be null or a live pointer previously returned by `mrelay_solver_create` (called at most once).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_destroy(handle: *mut GarmentSolverHandle) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{MeshMode, NamedEdge};
    use std::ffi::CString;

    #[test]
    fn ffi_negative_null_nan_and_buffer_too_small() {
        unsafe {
            assert_eq!(
                mrelay_garment_mesh_panel_json(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut()
                ),
                GarmentStatus::NullPtr as i32
            );
            let bad_floats = [1.0_f32, f32::NAN, 3.0];
            assert_eq!(
                mrelay_garment_check_finite(bad_floats.as_ptr(), bad_floats.len()),
                GarmentStatus::NonFiniteInput as i32
            );
            let good_floats = [1.0_f32, 2.0, 3.0];
            assert_eq!(
                mrelay_garment_check_finite(good_floats.as_ptr(), good_floats.len()),
                GarmentStatus::Ok as i32
            );
            let mut needed = 0usize;
            let mut tiny = [0u8; 8];
            let rc = mrelay_garment_presets_json(tiny.as_mut_ptr(), tiny.len(), &mut needed);
            assert_eq!(rc, GarmentStatus::BufferTooSmall as i32);
            assert!(needed > 100);

            let mut full = vec![0u8; needed];
            let rc2 = mrelay_garment_presets_json(full.as_mut_ptr(), full.len(), &mut needed);
            assert_eq!(rc2, GarmentStatus::Ok as i32);
            let presets: Vec<FabricPhysicsV2> = serde_json::from_slice(&full[..needed]).unwrap();
            assert_eq!(presets.len(), 10);

            let bad_json = CString::new("{not_valid_json").unwrap();
            assert_eq!(
                mrelay_garment_run_pipeline_json(
                    bad_json.as_ptr(),
                    full.as_mut_ptr(),
                    full.len(),
                    &mut needed
                ),
                GarmentStatus::JsonParse as i32
            );
        }
    }

    #[test]
    fn stateful_zero_copy_solver_handle_and_pattern_op_ffi() {
        let panel = PanelSpecV2 {
            id: "sq".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 50.0,
            mesh_mode: MeshMode::QuadAligned,
            outer_loop: vec![[0.0, 0.0], [0.20, 0.0], [0.20, 0.20], [0.0, 0.20]],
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

        // 1. Pattern Op FFI: CutAndSew
        let cut_req = serde_json::json!({
            "op": "cut_and_sew",
            "panel": panel,
            "cut_p0": [0.10, -0.05],
            "cut_p1": [0.10, 0.25],
            "new_id_a": "sq_l",
            "new_id_b": "sq_r",
            "seam_id": "mid_seam",
            "sew": true
        })
        .to_string();
        let c_cut = CString::new(cut_req).unwrap();
        let mut buf = vec![0u8; 65536];
        let mut out_len = 0usize;
        unsafe {
            let rc = mrelay_pattern_op_json(c_cut.as_ptr(), buf.as_mut_ptr(), buf.len(), &mut out_len);
            assert_eq!(rc, GarmentStatus::Ok as i32);
        }
        let cut_val: serde_json::Value = serde_json::from_slice(&buf[..out_len]).unwrap();
        assert_eq!(cut_val["panel_a"]["id"], "sq_l");
        assert_eq!(cut_val["panel_b"]["id"], "sq_r");

        // 2. Stateful Zero-Copy Solver Handle lifecycle
        let pipe_req = serde_json::json!({
            "panels": [panel],
            "frames": 0,
            "pinned_vertices": [0, 1],
            "solver_params": {
                "substeps": 2,
                "enable_body_collision": false,
                "enable_self_collision": false
            }
        })
        .to_string();
        let c_pipe = CString::new(pipe_req).unwrap();
        let mut handle: *mut GarmentSolverHandle = std::ptr::null_mut();
        unsafe {
            let rc = mrelay_solver_create(
                c_pipe.as_ptr(),
                &mut handle,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            );
            assert_eq!(rc, GarmentStatus::Ok as i32);
            assert!(!handle.is_null());

            let nv = mrelay_solver_num_verts(handle);
            let nt = mrelay_solver_num_tris(handle);
            assert!(nv >= 16 && nt >= 18);
            let p_ptr = mrelay_solver_positions_ptr(handle);
            let t_ptr = mrelay_solver_triangles_ptr(handle);
            let uv_ptr = mrelay_solver_uv_ptr(handle);
            let l_ptr = mrelay_solver_layers_ptr(handle);
            assert!(!p_ptr.is_null() && !t_ptr.is_null() && !uv_ptr.is_null() && !l_ptr.is_null());

            let y_before = *p_ptr.add((nv - 1) * 3 + 1);
            let rc_step = mrelay_solver_step(handle, 3, 1, 1.0, buf.as_mut_ptr(), buf.len(), &mut out_len);
            assert_eq!(rc_step, GarmentStatus::Ok as i32);
            let y_after = *p_ptr.add((nv - 1) * 3 + 1);
            assert!(y_after < y_before, "gravity should pull unpinned vertices downward");

            let pid = CString::new("sq").unwrap();
            let mut affected = 0usize;
            assert_eq!(
                mrelay_solver_apply_steam(handle, pid.as_ptr(), 0.1, 0.1, 0.5, 0.5, 1.0, &mut affected),
                GarmentStatus::Ok as i32
            );
            assert!(affected > 0);

            mrelay_solver_destroy(handle);
        }
    }
}
