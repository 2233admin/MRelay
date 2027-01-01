use garment_arrange::{
    arrange_panel, fit_bounding_volumes, fit_bounding_volumes_from_avatar_spec,
    layer_clone_panel as arrange_layer_clone_panel, parse_obj_avatar,
};
use garment_ir::{
    ArrangeSpecV2, AvatarSpec, DiagnosticIssue, DiagnosticReport, DiagnosticSeverity,
    DiagnosticSummary, DiagnosticsPod, EdgeRef, ElasticSpec, FabricPhysicsV2, GradingTableSpec,
    InternalLine, NotchSpec, PanelSpecV2, PinSpec, PointGradeRule, PressureZoneSpec,
    PuckeringSpec, ReverseMode, SeamSpecV2, SeamTapeSpec, SeamType, SolverConfigV3,
    SolverParadigm, SolverParamsPod, SteamZoneSpec, SublayerOrder, SymmetryLinkSpec, TackSpec,
    TopologyRemapReport, TopstitchSpec, TrimSpec, ZipperSpec, calibrated_presets,
};
use garment_mesh::{PanelMesh, inspect_mesh_quality, mesh_panel, mesh_panels_parallel};
use garment_pattern::{
    BodyMeasurementsRust, GradingRules, PleatKind, SpreadMode, add_edge_dart_with_remap, add_notch,
    add_seam_allowance, clone_symmetric_pattern, compute_non_destructive_cut_loop,
    convert_internal_line_to_hole, cut_panel_by_line_with_remap, cut_panel_by_polyline_with_remap,
    draft_patch_pocket_rust, draft_set_in_sleeve_rust, export_grading_rul,
    export_panels_to_aama_dxf, export_thick_obj, extract_panels_from_obj_uv,
    flatten_3d_patch_lscm_arap, generate_pleats, generate_topstitch_polylines,
    grade_panel_by_rules, grade_panel_pointwise, import_dirty_dxf_with_heal, import_grading_rul,
    import_panels_from_aama_dxf, layer_clone_panel as pattern_layer_clone_panel,
    merge_panels_along_edge_with_remap, offset_as_internal_line, pack_panel_uvs,
    promote_panel_to_brep, propagate_symmetry_edit, rotate_dart_with_remap, round_corner_fillet,
    set_edge_seam_allowance, slash_and_spread_with_remap, tessellate_brep_to_sew_loop,
    trace_internal_shape, true_edge_to_length, unfold_panel_along_edge_with_remap,
    walk_edge_length, walk_pattern_along_edge,
};
use garment_seam::{
    GarmentPanelOffsets, auto_infer_seams, check_sewing_lengths, compile_md_core_trims,
    compile_seams_with_specs, remap_topology_after_edit, sync_seam_anchors_from_notches,
};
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
    pub avatar: Option<AvatarSpec>,
    #[serde(default)]
    pub avatar_obj_text: Option<String>,
    #[serde(default)]
    pub pins: Vec<PinSpec>,
    #[serde(default)]
    pub tacks: Vec<TackSpec>,
    #[serde(default)]
    pub zippers: Vec<ZipperSpec>,
    #[serde(default)]
    pub topstitches: Vec<TopstitchSpec>,
    #[serde(default)]
    pub puckerings: Vec<PuckeringSpec>,
    #[serde(default)]
    pub seam_tapes: Vec<SeamTapeSpec>,
    #[serde(default)]
    pub steam_zones: Vec<SteamZoneSpec>,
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
    #[serde(default)]
    pub solver_v3: Option<SolverConfigV3>,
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
    pub self_intersections: u32,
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
        self_intersections: d.self_intersections,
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
    pub use_v3_pipeline: bool,
}

fn build_solver_session(
    req: PipelineRequest,
) -> Result<(GarmentSolverHandle, usize, bool), (GarmentStatus, String)> {
    let mut fabrics: HashMap<String, FabricPhysicsV2> = calibrated_presets()
        .into_iter()
        .map(|f| (f.name.clone(), f))
        .collect();
    for (k, v) in req.fabrics {
        v.validate()
            .map_err(|e| (GarmentStatus::JsonParse, e.to_string()))?;
        fabrics.insert(k, v);
    }

    let mut effective_avatar: Option<AvatarSpec> = req.avatar;
    if let Some(obj_text) = req.avatar_obj_text.as_deref()
        && !obj_text.trim().is_empty()
    {
        let (v_obj, t_obj) = parse_obj_avatar(obj_text)
            .map_err(|e| (GarmentStatus::ArrangeError, e.to_string()))?;
        let mut av = effective_avatar.unwrap_or_default();
        av.custom_mesh_verts = v_obj;
        av.custom_mesh_tris = t_obj;
        av.auto_fit_bv_from_mesh = true;
        effective_avatar = Some(av);
    }

    let bvs = if let Some(av) = effective_avatar.as_ref()
        && (!av.custom_mesh_verts.is_empty() || req.avatar_verts.len() >= 8)
    {
        fit_bounding_volumes_from_avatar_spec(av, &req.avatar_verts)
            .map_err(|e| (GarmentStatus::ArrangeError, e.to_string()))?
    } else if req.avatar_verts.len() >= 8 {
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
    let panel_spec_map: HashMap<String, PanelSpecV2> = req
        .panels
        .iter()
        .map(|p| (p.id.clone(), p.clone()))
        .collect();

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
                    arrange_layer_clone_panel(src, &spec.id, *mode, off_m, *turned_seam);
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
    let mut compiled_seams = compile_seams_with_specs(
        &all_seams,
        &req.elastics,
        &req.trims,
        &offsets,
        &panel_spec_map,
    )
    .map_err(|e| (GarmentStatus::SeamError, e.to_string()))?;
    if !req.zippers.is_empty() || !req.puckerings.is_empty() || !req.seam_tapes.is_empty() {
        compile_md_core_trims(
            &offsets,
            Some(&panel_spec_map),
            &all_seams,
            &req.zippers,
            &req.puckerings,
            &req.seam_tapes,
            &mut compiled_seams,
        )
        .map_err(|e| (GarmentStatus::SeamError, e.to_string()))?;
    }

    let mut solver = GarmentSolver::from_panels(&panel_meshes, &fabrics, compiled_seams)
        .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    if let Some(av) = effective_avatar.as_ref()
        && !av.custom_mesh_verts.is_empty()
        && !av.custom_mesh_tris.is_empty()
    {
        solver
            .set_avatar_spec(av)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    } else if !req.avatar_verts.is_empty() && !req.avatar_tris.is_empty() {
        solver.set_body_collider(req.avatar_verts, req.avatar_tris);
    }
    for &pin in &req.pinned_vertices {
        solver.pin_vertex(pin);
    }
    if !req.pins.is_empty() || !req.tacks.is_empty() {
        solver
            .set_pins_and_tacks(&req.pins, &req.tacks)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    }
    if !req.steam_zones.is_empty() {
        solver
            .apply_steam_zones(&req.steam_zones)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    }
    if !req.pressure_zones.is_empty() {
        solver
            .set_pressure_zones(req.pressure_zones)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
    }

    let base_params = apply_solver_params(req.solver_params);
    solver.params = base_params;
    let use_v3_pipeline = if let Some(cfg_v3) = req.solver_v3 {
        let is_v3 = cfg_v3.paradigm == SolverParadigm::AvbdSchurPaa;
        solver
            .set_config_v3(cfg_v3)
            .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        is_v3
    } else {
        false
    };

    let handle = GarmentSolverHandle {
        solver,
        panel_vertex_offsets: offsets.panel_vertex_offsets,
        panel_meshes,
        base_params,
        seam_count,
        use_v3_pipeline,
    };
    Ok((handle, req.frames, req.two_stage_weld))
}

pub fn run_pipeline_rust(req: PipelineRequest) -> Result<PipelineResponse, (GarmentStatus, String)> {
    let (mut handle, total_frames, two_stage_weld) = build_solver_session(req)?;
    let params = handle.base_params;
    let mut last_diag = DiagnosticsPod::default();

    if handle.use_v3_pipeline {
        if two_stage_weld && total_frames >= 2 {
            let stage1 = (total_frames / 3).max(1);
            handle.solver.params = params;
            handle.solver.params.weld_stage = 0;
            let _ = handle
                .solver
                .step_drape_v3(stage1)
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
            handle.solver.weld_seams_and_add_bend(0.015, 0.015);
            handle.solver.params.weld_stage = 1;
            handle.solver.params.inflate_progress = 1.0;
            last_diag = handle
                .solver
                .step_drape_v3(total_frames.saturating_sub(stage1))
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        } else if total_frames > 0 {
            handle.solver.params = params;
            last_diag = handle
                .solver
                .step_drape_v3(total_frames)
                .map_err(|e| (GarmentStatus::SolverError, e.to_string()))?;
        }
    } else if two_stage_weld && total_frames >= 2 {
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

fn attach_remap_report(
    panel: &PanelSpecV2,
    report: &TopologyRemapReport,
) -> Result<serde_json::Value, String> {
    let mut val = serde_json::to_value(panel).map_err(|e| e.to_string())?;
    let rep_val = serde_json::to_value(report).map_err(|e| e.to_string())?;
    if let serde_json::Value::Object(ref mut map) = val {
        map.insert("remap_report".into(), rep_val);
    }
    Ok(val)
}

fn add_internal_dart_rust(
    panel: &PanelSpecV2,
    center_xy: [f32; 2],
    length_m: f32,
    width_m: f32,
    dart_id: &str,
) -> Result<(PanelSpecV2, SeamSpecV2), String> {
    if !center_xy[0].is_finite() || !center_xy[1].is_finite() {
        return Err("internal dart center_xy must be finite".into());
    }
    if !length_m.is_finite() || length_m <= 0.01 || !width_m.is_finite() || width_m <= 0.002 {
        return Err("internal dart requires length_m > 0.01 and width_m > 0.002".into());
    }
    if dart_id.trim().is_empty() {
        return Err("dart_id must be non-empty".into());
    }
    let round5 = |v: f32| (v * 100_000.0).round() / 100_000.0;
    let cx = center_xy[0];
    let cy = center_xy[1];
    let half_l = 0.5 * length_m;
    let half_w = 0.5 * width_m;
    let top = [round5(cx), round5(cy + half_l)];
    let bot = [round5(cx), round5(cy - half_l)];
    let left_mid = [round5(cx - half_w), round5(cy)];
    let right_mid = [round5(cx + half_w), round5(cy)];

    let left_id = format!("{dart_id}_left");
    let right_id = format!("{dart_id}_right");
    let crease_id = format!("{dart_id}_crease");

    let mut out = panel.clone();
    out.internal_lines.push(InternalLine {
        id: left_id.clone(),
        points_2d: vec![bot, left_mid, top],
        fold_angle_deg: Some(180.0),
        fold_strength: 0.0,
    });
    out.internal_lines.push(InternalLine {
        id: right_id.clone(),
        points_2d: vec![bot, right_mid, top],
        fold_angle_deg: Some(180.0),
        fold_strength: 0.0,
    });
    out.internal_lines.push(InternalLine {
        id: crease_id,
        points_2d: vec![bot, top],
        fold_angle_deg: Some(0.0),
        fold_strength: 75.0,
    });

    let seam = SeamSpecV2 {
        id: format!("{dart_id}_seam"),
        side_m: vec![EdgeRef::internal_line(&panel.id, left_id, 0.0, 1.0)],
        side_n: vec![EdgeRef::internal_line(&panel.id, right_id, 0.0, 1.0)],
        reverse: ReverseMode::Forward,
        anchors: vec![],
        seam_type: SeamType::Turned,
        fold_angle_deg: 0.0,
        fold_strength: 75.0,
        tension: None,
        sublayer: SublayerOrder::Auto,
        tape: None,
        weld: true,
        add_bend_across_weld: true,
        compliance: 1e-5,
        ..Default::default()
    };

    Ok((out, seam))
}

fn propagate_symmetry_rust(
    panels: Vec<PanelSpecV2>,
    mut seams: Vec<SeamSpecV2>,
    edited_panel_id: &str,
    links: &[SymmetryLinkSpec],
) -> Result<serde_json::Value, String> {
    let orig_order: Vec<String> = panels.iter().map(|p| p.id.clone()).collect();
    let mut panel_map: HashMap<String, PanelSpecV2> =
        panels.into_iter().map(|p| (p.id.clone(), p)).collect();
    let report = propagate_symmetry_edit(&mut panel_map, &mut seams, edited_panel_id, links)
        .map_err(|e| e.to_string())?;
    let mut updated_panels: Vec<PanelSpecV2> = Vec::with_capacity(panel_map.len());
    for id in orig_order {
        if let Some(p) = panel_map.remove(&id) {
            updated_panels.push(p);
        }
    }
    let mut remaining: Vec<(String, PanelSpecV2)> = panel_map.into_iter().collect();
    remaining.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, p) in remaining {
        updated_panels.push(p);
    }
    Ok(serde_json::json!({
        "panels": updated_panels,
        "seams": seams,
        "remap_report": report,
    }))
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
    WalkPattern {
        stationary: PanelSpecV2,
        stat_edge: String,
        mobile: PanelSpecV2,
        mob_edge: String,
        #[serde(default = "default_half")]
        u_walk: f32,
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
    SetEdgeSeamAllowance {
        panel: PanelSpecV2,
        edge_name: String,
        allowance_mm: f32,
    },
    PromoteToBrep {
        panel: PanelSpecV2,
    },
    TessellateBrep {
        panel: PanelSpecV2,
        #[serde(default = "default_chord_tol_m")]
        chord_tol_m: f32,
    },
    ComputeCutLoop {
        panel: PanelSpecV2,
    },
    PropagateSymmetry {
        panels: Vec<PanelSpecV2>,
        #[serde(default)]
        seams: Vec<SeamSpecV2>,
        edited_panel_id: String,
        links: Vec<SymmetryLinkSpec>,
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
    CutByPolyline {
        panel: PanelSpecV2,
        polyline: Vec<[f32; 2]>,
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
    AddInternalDart {
        panel: PanelSpecV2,
        center_xy: [f32; 2],
        #[serde(default = "default_internal_dart_len")]
        length_m: f32,
        #[serde(default = "default_internal_dart_width")]
        width_m: f32,
        #[serde(default = "default_internal_dart_id")]
        dart_id: String,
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
    TraceInternalShape {
        panel: PanelSpecV2,
        line_ids: Vec<String>,
        new_panel_id: String,
    },
    ConvertLineToHole {
        panel: PanelSpecV2,
        line_id: String,
    },
    AddNotch {
        panel: PanelSpecV2,
        notch: NotchSpec,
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
    GradePointwise {
        panel: PanelSpecV2,
        #[serde(default)]
        rules: Vec<PointGradeRule>,
        #[serde(default = "default_one_f32")]
        size_steps: f32,
    },
    ExportRul {
        panel_id: String,
        table: GradingTableSpec,
    },
    ImportRul {
        rul_text: String,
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

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatternOpV040Request {
    LayerClone {
        panel: PanelSpecV2,
        #[serde(default = "default_layer_clone_dir")]
        offset_direction: String,
        new_id: String,
    },
}

fn default_layer_clone_dir() -> String {
    "over".into()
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
fn default_chord_tol_m() -> f32 {
    0.002
}
fn default_half() -> f32 {
    0.5
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_internal_dart_len() -> f32 {
    0.12
}
fn default_internal_dart_width() -> f32 {
    0.02
}
fn default_internal_dart_id() -> String {
    "fisheye_dart".into()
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
        PatternOpRequest::WalkPattern {
            stationary,
            stat_edge,
            mobile,
            mob_edge,
            u_walk,
        } => {
            let frame = walk_pattern_along_edge(&stationary, &stat_edge, &mobile, &mob_edge, u_walk)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(frame).map_err(|e| e.to_string())?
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
            let out =
                offset_as_internal_line(&panel, &line_name, offset_m, fold_angle_deg, fold_strength)
                    .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::AddSeamAllowance { panel, allowance_m } => {
            let out = add_seam_allowance(&panel, allowance_m).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::SetEdgeSeamAllowance {
            panel,
            edge_name,
            allowance_mm,
        } => {
            let out = set_edge_seam_allowance(&panel, &edge_name, allowance_mm)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::PromoteToBrep { panel } => {
            let out = promote_panel_to_brep(&panel);
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::TessellateBrep {
            mut panel,
            chord_tol_m,
        } => {
            tessellate_brep_to_sew_loop(&mut panel, chord_tol_m).map_err(|e| e.to_string())?;
            serde_json::to_value(panel).map_err(|e| e.to_string())?
        }
        PatternOpRequest::ComputeCutLoop { mut panel } => {
            let cut_loop = compute_non_destructive_cut_loop(&panel).map_err(|e| e.to_string())?;
            panel.cut_loop = cut_loop.clone();
            serde_json::json!({ "cut_loop": cut_loop, "panel": panel })
        }
        PatternOpRequest::PropagateSymmetry {
            panels,
            seams,
            edited_panel_id,
            links,
        } => propagate_symmetry_rust(panels, seams, &edited_panel_id, &links)?,
        PatternOpRequest::CutAndSew {
            panel,
            cut_p0,
            cut_p1,
            new_id_a,
            new_id_b,
            seam_id,
            sew,
        } => {
            let (panel_a, panel_b, seam, remap_report) =
                cut_panel_by_line_with_remap(&panel, cut_p0, cut_p1, &new_id_a, &new_id_b, &seam_id, sew)
                    .map_err(|e| e.to_string())?;
            serde_json::json!({
                "panel_a": panel_a,
                "panel_b": panel_b,
                "seam": seam,
                "remap_report": remap_report,
            })
        }
        PatternOpRequest::CutByPolyline {
            panel,
            polyline,
            new_id_a,
            new_id_b,
            seam_id,
            sew,
        } => {
            let (panel_a, panel_b, seam, remap_report) = cut_panel_by_polyline_with_remap(
                &panel, &polyline, &new_id_a, &new_id_b, &seam_id, sew,
            )
            .map_err(|e| e.to_string())?;
            serde_json::json!({
                "panel_a": panel_a,
                "panel_b": panel_b,
                "seam": seam,
                "remap_report": remap_report,
            })
        }
        PatternOpRequest::MergePanels {
            panel_a,
            edge_a,
            panel_b,
            edge_b,
            merged_id,
        } => {
            let (out, remap_report) = merge_panels_along_edge_with_remap(
                &panel_a, &edge_a, &panel_b, &edge_b, &merged_id,
            )
            .map_err(|e| e.to_string())?;
            attach_remap_report(&out, &remap_report)?
        }
        PatternOpRequest::Unfold {
            panel,
            fold_edge_name,
            new_id,
        } => {
            let (out, remap_report) =
                unfold_panel_along_edge_with_remap(&panel, &fold_edge_name, &new_id)
                    .map_err(|e| e.to_string())?;
            attach_remap_report(&out, &remap_report)?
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
            let (out_panel, seam, remap_report) = add_edge_dart_with_remap(
                &panel,
                &edge_name,
                center_u,
                dart_width_m,
                dart_depth_m,
                &dart_name,
            )
            .map_err(|e| e.to_string())?;
            serde_json::json!({
                "panel": out_panel,
                "dart_seam": seam,
                "remap_report": remap_report,
            })
        }
        PatternOpRequest::AddInternalDart {
            panel,
            center_xy,
            length_m,
            width_m,
            dart_id,
        } => {
            let (out_panel, seam) =
                add_internal_dart_rust(&panel, center_xy, length_m, width_m, &dart_id)?;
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
            let (out_panel, rotated_deg, remap_report) = rotate_dart_with_remap(
                &panel,
                &dart_leg_a,
                &dart_leg_b,
                pivot_xy,
                &target_edge_name,
                target_u,
            )
            .map_err(|e| e.to_string())?;
            serde_json::json!({
                "panel": out_panel,
                "rotated_angle_deg": rotated_deg,
                "remap_report": remap_report,
            })
        }
        PatternOpRequest::SlashAndSpread {
            panel,
            slash_edge_name,
            slash_u,
            hinge_xy,
            amount,
            mode,
        } => {
            let (out, remap_report) = slash_and_spread_with_remap(
                &panel,
                &slash_edge_name,
                slash_u,
                hinge_xy,
                amount,
                mode,
            )
            .map_err(|e| e.to_string())?;
            attach_remap_report(&out, &remap_report)?
        }
        PatternOpRequest::TraceInternalShape {
            panel,
            line_ids,
            new_panel_id,
        } => {
            let out = trace_internal_shape(&panel, &line_ids, &new_panel_id)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::ConvertLineToHole { panel, line_id } => {
            let out =
                convert_internal_line_to_hole(&panel, &line_id).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::AddNotch { panel, notch } => {
            let out = add_notch(&panel, notch).map_err(|e| e.to_string())?;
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
        PatternOpRequest::GradePointwise {
            panel,
            rules,
            size_steps,
        } => {
            let effective = if rules.is_empty() {
                &panel.grading_rules
            } else {
                &rules
            };
            let out = grade_panel_pointwise(&panel, effective, size_steps)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
        PatternOpRequest::ExportRul { panel_id, table } => {
            let rul = export_grading_rul(&panel_id, &table);
            serde_json::json!({
                "rul": rul,
                "panel_id": panel_id,
                "rule_count": table.rules.len(),
            })
        }
        PatternOpRequest::ImportRul { rul_text } => {
            let table = import_grading_rul(&rul_text).map_err(|e| e.to_string())?;
            serde_json::to_value(table).map_err(|e| e.to_string())?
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

pub fn run_pattern_op_v040_rust(req: PatternOpV040Request) -> Result<serde_json::Value, String> {
    let val = match req {
        PatternOpV040Request::LayerClone {
            panel,
            offset_direction,
            new_id,
        } => {
            let out = pattern_layer_clone_panel(&panel, &offset_direction, &new_id)
                .map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())?
        }
    };
    Ok(val)
}

static VERSION_CSTR: &[u8] = b"0.4.0-rust2024-md-cad-md-core-avbd-schur-paa\0";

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
        let result = if let Ok(req) = serde_json::from_str::<PatternOpRequest>(s) {
            run_pattern_op_rust(req)
        } else if let Ok(req_v040) = serde_json::from_str::<PatternOpV040Request>(s) {
            run_pattern_op_v040_rust(req_v040)
        } else {
            return GarmentStatus::JsonParse as i32;
        };
        match result {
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
/// `handle` must be null or a live pointer previously returned by `mrelay_solver_create` (or `garment_solver_create`), called at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mrelay_solver_destroy(handle: *mut GarmentSolverHandle) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

/// Alias for `mrelay_solver_create` using the v0.3.0 `garment_solver_*` naming convention.
///
/// # Safety
/// Same safety contract as `mrelay_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_create(
    req_json: *const c_char,
    out_handle: *mut *mut GarmentSolverHandle,
    err_buf: *mut u8,
    err_cap: usize,
    err_len: *mut usize,
) -> i32 {
    unsafe { mrelay_solver_create(req_json, out_handle, err_buf, err_cap, err_len) }
}

/// Alias for `mrelay_solver_destroy` using the v0.3.0 `garment_solver_*` naming convention.
///
/// # Safety
/// Same safety contract as `mrelay_solver_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_destroy(handle: *mut GarmentSolverHandle) {
    unsafe { mrelay_solver_destroy(handle) }
}

// ---------------------------------------------------------------------------
// v0.3.0 Dedicated C ABI Exports (Pattern B-Rep & CAD, Seam, Mesh, Solver V3)
// ---------------------------------------------------------------------------

unsafe fn dispatch_tagged_pattern_op(
    op_tag: &str,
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
        let Ok(mut val) = serde_json::from_str::<serde_json::Value>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        if let serde_json::Value::Object(ref mut map) = val {
            if matches!(
                op_tag,
                "promote_to_brep" | "tessellate_brep" | "compute_cut_loop"
            ) && !map.contains_key("panel")
                && map.contains_key("outer_loop")
            {
                let panel_val = serde_json::Value::Object(std::mem::take(map));
                map.insert("panel".into(), panel_val);
            }
            map.insert("op".into(), serde_json::Value::String(op_tag.into()));
        }
        let Ok(req) = serde_json::from_value::<PatternOpRequest>(val) else {
            return GarmentStatus::JsonParse as i32;
        };
        match run_pattern_op_rust(req) {
            Ok(out_val) => match serde_json::to_string(&out_val) {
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

macro_rules! define_garment_pattern_ffi {
    ($fn_name:ident, $op_tag:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Safety
        /// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            req_json: *const c_char,
            out_buf: *mut u8,
            out_cap: usize,
            out_len: *mut usize,
        ) -> i32 {
            unsafe { dispatch_tagged_pattern_op($op_tag, req_json, out_buf, out_cap, out_len) }
        }
    };
}

define_garment_pattern_ffi!(
    garment_pattern_promote_to_brep,
    "promote_to_brep",
    "Promote a polygonal PanelSpecV2 into a parametric B-Rep with anchors and curve edges."
);
define_garment_pattern_ffi!(
    garment_pattern_tessellate_brep,
    "tessellate_brep",
    "Tessellate a B-Rep PanelSpecV2 back into a Sew Line polyline and NamedEdges."
);
define_garment_pattern_ffi!(
    garment_pattern_compute_cut_loop,
    "compute_cut_loop",
    "Compute non-destructive Cut Line loop from Sew Line + seam allowances."
);
define_garment_pattern_ffi!(
    garment_pattern_propagate_symmetry,
    "propagate_symmetry",
    "Propagate an edit across SymmetryLinkSpec pairs and return updated panels, seams, and TopologyRemapReport."
);
define_garment_pattern_ffi!(
    garment_pattern_walk_pattern,
    "walk_pattern",
    "Rigid-body rolling Walk Pattern along stationary and mobile panel edges -> WalkPatternFrame."
);
define_garment_pattern_ffi!(
    garment_pattern_cut_by_polyline,
    "cut_by_polyline",
    "Cut a panel along an arbitrary multi-segment polyline -> panel_a, panel_b, seam, remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_cut_and_sew,
    "cut_and_sew",
    "Cut a panel along a line segment and optionally sew -> panel_a, panel_b, seam, remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_merge,
    "merge_panels",
    "Merge two panels along a shared edge -> merged panel with attached remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_unfold,
    "unfold",
    "Unfold a half-panel symmetrically across a mirror edge -> unfolded panel with attached remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_add_edge_dart,
    "add_edge_dart",
    "Insert a V-dart on a named boundary edge -> panel, dart_seam, remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_rotate_dart,
    "rotate_dart",
    "Pivot/rotate an existing edge dart to a new edge -> panel, dart_seam, remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_slash_and_spread,
    "slash_and_spread",
    "Slash and spread a panel for fullness/flare -> expanded panel with attached remap_report."
);
define_garment_pattern_ffi!(
    garment_pattern_set_edge_seam_allowance,
    "set_edge_seam_allowance",
    "Set per-edge non-destructive seam allowance in mm and recompute Cut Line."
);
define_garment_pattern_ffi!(
    garment_pattern_trace_internal_shape,
    "trace_internal_shape",
    "Trace closed internal lines into a new standalone PanelSpecV2."
);
define_garment_pattern_ffi!(
    garment_pattern_convert_line_to_hole,
    "convert_line_to_hole",
    "Convert a closed internal line into a panel cutout hole."
);
define_garment_pattern_ffi!(
    garment_pattern_add_notch,
    "add_notch",
    "Attach a tailoring NotchSpec to a named boundary edge."
);
define_garment_pattern_ffi!(
    garment_pattern_add_internal_dart,
    "add_internal_dart",
    "Insert an interior fisheye/contour dart as internal lines plus an internal-line SeamSpecV2."
);
define_garment_pattern_ffi!(
    garment_pattern_grade_pointwise,
    "grade_pointwise",
    "Apply point-wise ASTM/AAMA grading rules (mm/size) to a panel."
);
define_garment_pattern_ffi!(
    garment_pattern_export_rul,
    "export_rul",
    "Export a GradingTableSpec to ASTM D6673 .rul text."
);
define_garment_pattern_ffi!(
    garment_pattern_import_rul,
    "import_rul",
    "Parse ASTM D6673 .rul text into a GradingTableSpec."
);

#[derive(Debug, Deserialize)]
struct SeamRemapRequest {
    #[serde(default)]
    seams: Vec<SeamSpecV2>,
    #[serde(default)]
    elastics: Vec<ElasticSpec>,
    #[serde(default)]
    trims: Vec<TrimSpec>,
    remap_report: TopologyRemapReport,
}

/// Automatically remap `seams`, `elastics`, and `trims` after a structural pattern edit using its `TopologyRemapReport`.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_seam_remap_after_edit(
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
        let Ok(mut req) = serde_json::from_str::<SeamRemapRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let stats = remap_topology_after_edit(
            &mut req.seams,
            &mut req.elastics,
            &mut req.trims,
            &req.remap_report,
        );
        let resp = serde_json::json!({
            "seams": req.seams,
            "elastics": req.elastics,
            "trims": req.trims,
            "stats": stats,
        });
        match serde_json::to_string(&resp) {
            Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[derive(Debug, Deserialize)]
struct SyncNotchesRequest {
    #[serde(default)]
    seam: Option<SeamSpecV2>,
    #[serde(default)]
    seams: Vec<SeamSpecV2>,
    panels: Vec<PanelSpecV2>,
}

/// Synchronize seam anchor pairs `[u_m, u_n]` from matching panel tailoring notches.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_seam_sync_anchors_from_notches(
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
        let Ok(mut req) = serde_json::from_str::<SyncNotchesRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let panel_map: HashMap<String, PanelSpecV2> = req
            .panels
            .into_iter()
            .map(|p| (p.id.clone(), p))
            .collect();
        let resp = if let Some(mut seam) = req.seam {
            let synced = sync_seam_anchors_from_notches(&mut seam, &panel_map);
            serde_json::json!({
                "seam": seam,
                "anchors_synced": synced,
            })
        } else {
            let mut total_synced = 0usize;
            for seam in &mut req.seams {
                total_synced += sync_seam_anchors_from_notches(seam, &panel_map);
            }
            serde_json::json!({
                "seams": req.seams,
                "anchors_synced": total_synced,
            })
        };
        match serde_json::to_string(&resp) {
            Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Mesh a `PanelSpecV2` (either raw panel JSON or `{"panel": ...}`) and return its `MeshQualityReport` JSON.
///
/// # Safety
/// `spec_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_mesh_inspect_quality(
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
        let Ok(val) = serde_json::from_str::<serde_json::Value>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let panel_val = if let Some(inner) = val.get("panel") {
            inner.clone()
        } else {
            val
        };
        let Ok(spec) = serde_json::from_value::<PanelSpecV2>(panel_val) else {
            return GarmentStatus::JsonParse as i32;
        };
        match mesh_panel(&spec) {
            Ok(mesh) => {
                let report = inspect_mesh_quality(&mesh);
                match serde_json::to_string(&report) {
                    Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                    Err(_) => GarmentStatus::JsonParse as i32,
                }
            }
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

/// Configure `SolverConfigV3` (`AvbdSchurPaa`, contact barrier mode, cubic `I_5` strain model, adjoint flag) on a live solver handle.
///
/// # Safety
/// `handle` must be a live pointer returned by `mrelay_solver_create` / `garment_solver_create`;
/// `config_v3_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_set_config_v3(
    handle: *mut GarmentSolverHandle,
    config_v3_json: *const c_char,
) -> i32 {
    match catch_unwind(|| {
        if handle.is_null() || config_v3_json.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let Ok(s) = unsafe { CStr::from_ptr(config_v3_json) }.to_str() else {
            return GarmentStatus::InvalidUtf8 as i32;
        };
        let Ok(cfg) = serde_json::from_str::<SolverConfigV3>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        if cfg.validate().is_err() {
            return GarmentStatus::SolverError as i32;
        }
        let h = unsafe { &mut *handle };
        if h.solver.set_config_v3(cfg).is_err() {
            return GarmentStatus::SolverError as i32;
        }
        GarmentStatus::Ok as i32
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Execute a single frame using the v0.3.0 `AvbdSchurPaa` solver core and optionally write `DiagnosticsPod` to `out_diag`.
///
/// # Safety
/// `handle` must be a live solver handle; `out_diag` must be null or a valid writable pointer to `DiagnosticsPod`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_step_v3(
    handle: *mut GarmentSolverHandle,
    out_diag: *mut DiagnosticsPod,
) -> i32 {
    match catch_unwind(|| {
        if handle.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let h = unsafe { &mut *handle };
        match h.solver.step_v3() {
            Ok(diag) => {
                if !out_diag.is_null() {
                    unsafe {
                        *out_diag = diag;
                    }
                }
                GarmentStatus::Ok as i32
            }
            Err(_) => GarmentStatus::SolverError as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Execute multi-frame (and multi-layer ordered) draping using the v0.3.0 `AvbdSchurPaa` solver core.
///
/// # Safety
/// `handle` must be a live solver handle; `out_diag` must be null or a valid writable pointer to `DiagnosticsPod`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_drape_v3(
    handle: *mut GarmentSolverHandle,
    frames: u32,
    out_diag: *mut DiagnosticsPod,
) -> i32 {
    match catch_unwind(|| {
        if handle.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let h = unsafe { &mut *handle };
        match h.solver.step_drape_v3(frames.max(1) as usize) {
            Ok(diag) => {
                if !out_diag.is_null() {
                    unsafe {
                        *out_diag = diag;
                    }
                }
                GarmentStatus::Ok as i32
            }
            Err(_) => GarmentStatus::SolverError as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

/// Compute implicit-function-theorem adjoint sensitivities of `L(x) = 0.5 * sum_i w_i * ||x_i - x_i^target||^2`
/// and write the `AdjointSensitivityReport` JSON to `out_json_buf`.
///
/// # Safety
/// `handle` must be live; `target_positions_ptr` must point to `3 * n_verts` readable `f32` values;
/// `vertex_weights_ptr` may be null (uniform weight 1.0) or point to `n_verts` readable `f32` values;
/// `out_json_buf` must be writable for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_solver_adjoint_sensitivity(
    handle: *mut GarmentSolverHandle,
    target_positions_ptr: *const f32,
    vertex_weights_ptr: *const f32,
    n_verts: usize,
    out_json_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    match catch_unwind(|| {
        if handle.is_null() || target_positions_ptr.is_null() {
            return GarmentStatus::NullPtr as i32;
        }
        let h = unsafe { &*handle };
        if n_verts != h.solver.pos.len() {
            let err_json = serde_json::json!({
                "error": format!(
                    "n_verts {} does not match solver vertex count {}",
                    n_verts,
                    h.solver.pos.len()
                )
            })
            .to_string();
            let _ = write_json_out(&err_json, out_json_buf, cap, out_len);
            return GarmentStatus::SolverError as i32;
        }
        let raw_targets = unsafe { std::slice::from_raw_parts(target_positions_ptr, n_verts * 3) };
        if !raw_targets.iter().all(|v| v.is_finite()) {
            return GarmentStatus::NonFiniteInput as i32;
        }
        let targets: Vec<[f32; 3]> = raw_targets.as_chunks::<3>().0.to_vec();
        let weights: Vec<f32> = if vertex_weights_ptr.is_null() {
            Vec::new()
        } else {
            let ws = unsafe { std::slice::from_raw_parts(vertex_weights_ptr, n_verts) };
            if !ws.iter().all(|v| v.is_finite()) {
                return GarmentStatus::NonFiniteInput as i32;
            }
            ws.to_vec()
        };
        match h.solver.compute_adjoint_sensitivity(&targets, &weights) {
            Ok(report) => match serde_json::to_string(&report) {
                Ok(out) => write_json_out(&out, out_json_buf, cap, out_len) as i32,
                Err(_) => GarmentStatus::JsonParse as i32,
            },
            Err(e) => {
                let err_json = serde_json::json!({"error": e.to_string()}).to_string();
                let _ = write_json_out(&err_json, out_json_buf, cap, out_len);
                GarmentStatus::SolverError as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

// ---------------------------------------------------------------------------
// v0.4.0 Dedicated C ABI Exports (Dirty DXF Heal, Auto-Sew, Sewing Audit,
// 0-1 UV Packing, Watertight Thick OBJ Export, Topstitch Polylines)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct HealDxfRequest {
    dxf_text: String,
    #[serde(default)]
    unit_override: Option<String>,
    #[serde(default)]
    rdp_eps_mm: f32,
}

/// Import and heal a dirty real-world DXF (arbitrary layers, loose LINE/ARC/SPLINE chains,
/// open gaps, bowties, CW winding, unit auto-inference, concentric Cut/Sew separation).
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_pattern_heal_dxf_json(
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
        let Ok(req) = serde_json::from_str::<HealDxfRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match import_dirty_dxf_with_heal(&req.dxf_text, req.unit_override.as_deref(), req.rdp_eps_mm)
        {
            Ok((panels, report)) => {
                let resp = serde_json::json!({ "panels": panels, "report": report });
                match serde_json::to_string(&resp) {
                    Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                    Err(_) => GarmentStatus::JsonParse as i32,
                }
            }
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

#[derive(Debug, Deserialize)]
struct AutoInferSeamsRequest {
    panels: Vec<PanelSpecV2>,
    #[serde(default = "default_auto_sew_tol")]
    length_tol_pct: f32,
}

fn default_auto_sew_tol() -> f32 {
    0.15
}

/// Infer garment seams automatically across panels via semantic edge compatibility,
/// arc-length similarity, and greedy maximum-weight bipartite matching with tangent anti-twist.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_seam_auto_infer_json(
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
        let Ok(req) = serde_json::from_str::<AutoInferSeamsRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let report = auto_infer_seams(&req.panels, req.length_tol_pct);
        match serde_json::to_string(&report) {
            Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[derive(Debug, Deserialize)]
struct CheckSewingLengthsRequest {
    panels: Vec<PanelSpecV2>,
    seams: Vec<SeamSpecV2>,
    #[serde(default = "default_seam_len_thresh_mm")]
    threshold_mm: f32,
}

fn default_seam_len_thresh_mm() -> f32 {
    25.4
}

/// Audit sewing line arc lengths and directional notch parity against Marvelous Designer's
/// 25.4 mm (1-inch) mismatch threshold.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_seam_check_lengths_json(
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
        let Ok(req) = serde_json::from_str::<CheckSewingLengthsRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let alerts = check_sewing_lengths(&req.panels, &req.seams, req.threshold_mm);
        let resp = serde_json::json!({
            "alerts": alerts,
            "threshold_mm": req.threshold_mm,
        });
        match serde_json::to_string(&resp) {
            Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[derive(Debug, Deserialize)]
struct UvPackRequest {
    panels: Vec<PanelSpecV2>,
    #[serde(default = "default_uv_pack_margin")]
    margin: f32,
}

fn default_uv_pack_margin() -> f32 {
    0.01
}

/// Metric-preserving 2D shelf/skyline UV packing of panels into `[0, 1]^2` with zero overlap.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_uv_pack_json(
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
        let Ok(req) = serde_json::from_str::<UvPackRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match pack_panel_uvs(&req.panels, req.margin) {
            Ok(res) => match serde_json::to_string(&res) {
                Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                Err(_) => GarmentStatus::JsonParse as i32,
            },
            Err(e) => {
                let err_json = serde_json::json!({"error": e.to_string()}).to_string();
                let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                GarmentStatus::PatternError as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[derive(Debug, Deserialize)]
struct ExportThickObjRequest {
    verts: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    #[serde(default)]
    panel_ids: Vec<String>,
    #[serde(default)]
    panel_vertex_offsets: Vec<usize>,
    #[serde(default)]
    panel_thickness_mm: Vec<f32>,
    #[serde(default)]
    uvs: Option<Vec<[f32; 2]>>,
}

/// Export a watertight double-sided thick Wavefront OBJ shell (front + back + stitched rim).
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_mesh_export_thick_obj(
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
        let Ok(req) = serde_json::from_str::<ExportThickObjRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        let obj = export_thick_obj(
            &req.verts,
            &req.tris,
            &req.panel_ids,
            &req.panel_vertex_offsets,
            &req.panel_thickness_mm,
            req.uvs.as_deref(),
        );
        let resp = serde_json::json!({
            "obj": obj,
            "byte_len": obj.len(),
        });
        match serde_json::to_string(&resp) {
            Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
            Err(_) => GarmentStatus::JsonParse as i32,
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[derive(Debug, Deserialize)]
struct TopstitchPolylinesRequest {
    panel: PanelSpecV2,
    #[serde(alias = "topstitch")]
    spec: TopstitchSpec,
}

/// Generate 2D topstitch dashed polylines inward from a panel boundary edge.
///
/// # Safety
/// `req_json` must be a valid NUL-terminated UTF-8 C string; `out_buf` writable for `out_cap`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn garment_topstitch_polylines_json(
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
        let Ok(req) = serde_json::from_str::<TopstitchPolylinesRequest>(s) else {
            return GarmentStatus::JsonParse as i32;
        };
        match generate_topstitch_polylines(&req.panel, &req.spec) {
            Ok(polylines) => {
                let resp = serde_json::json!({
                    "polylines": polylines,
                    "dash_count": polylines.len(),
                    "color_hex": req.spec.color_hex,
                });
                match serde_json::to_string(&resp) {
                    Ok(out) => write_json_out(&out, out_buf, out_cap, out_len) as i32,
                    Err(_) => GarmentStatus::JsonParse as i32,
                }
            }
            Err(e) => {
                let err_json = serde_json::json!({"error": e.to_string()}).to_string();
                let _ = write_json_out(&err_json, out_buf, out_cap, out_len);
                GarmentStatus::PatternError as i32
            }
        }
    }) {
        Ok(code) => code,
        Err(_) => GarmentStatus::PanicCaught as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{AdjointSensitivityReport, MeshMode, NamedEdge};
    use std::ffi::CString;

    fn sample_square_panel(id: &str) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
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
            ..Default::default()
        }
    }

    fn call_json_ffi(
        func: unsafe extern "C" fn(*const c_char, *mut u8, usize, *mut usize) -> i32,
        payload: &serde_json::Value,
    ) -> serde_json::Value {
        let req_str = CString::new(payload.to_string()).unwrap();
        let mut buf = vec![0u8; 262_144];
        let mut out_len = 0usize;
        let rc = unsafe { func(req_str.as_ptr(), buf.as_mut_ptr(), buf.len(), &mut out_len) };
        assert_eq!(
            rc,
            GarmentStatus::Ok as i32,
            "FFI call failed (rc={rc}): {}",
            String::from_utf8_lossy(&buf[..out_len])
        );
        serde_json::from_slice(&buf[..out_len]).unwrap()
    }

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
        let panel = sample_square_panel("sq");

        // 1. Pattern Op FFI: CutAndSew (now also emits remap_report)
        let cut_val = call_json_ffi(
            mrelay_pattern_op_json,
            &serde_json::json!({
                "op": "cut_and_sew",
                "panel": panel,
                "cut_p0": [0.10, -0.05],
                "cut_p1": [0.10, 0.25],
                "new_id_a": "sq_l",
                "new_id_b": "sq_r",
                "seam_id": "mid_seam",
                "sew": true
            }),
        );
        assert_eq!(cut_val["panel_a"]["id"], "sq_l");
        assert_eq!(cut_val["panel_b"]["id"], "sq_r");
        assert!(cut_val["remap_report"]["remapped_edges"].is_array());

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
        let mut buf = vec![0u8; 65536];
        let mut out_len = 0usize;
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
            let rc_step =
                mrelay_solver_step(handle, 3, 1, 1.0, buf.as_mut_ptr(), buf.len(), &mut out_len);
            assert_eq!(rc_step, GarmentStatus::Ok as i32);
            let y_after = *p_ptr.add((nv - 1) * 3 + 1);
            assert!(
                y_after < y_before,
                "gravity should pull unpinned vertices downward"
            );

            let pid = CString::new("sq").unwrap();
            let mut affected = 0usize;
            assert_eq!(
                mrelay_solver_apply_steam(
                    handle,
                    pid.as_ptr(),
                    0.1,
                    0.1,
                    0.5,
                    0.5,
                    1.0,
                    &mut affected
                ),
                GarmentStatus::Ok as i32
            );
            assert!(affected > 0);

            mrelay_solver_destroy(handle);
        }
    }

    #[test]
    fn v030_brep_cad_symmetry_remap_and_mesh_quality_ffi() {
        let sq = sample_square_panel("bodice_l");

        // 1. Promote to B-Rep -> set per-edge seam allowance -> compute Cut Line -> tessellate
        let brep_val = call_json_ffi(
            garment_pattern_promote_to_brep,
            &serde_json::json!({ "panel": sq }),
        );
        assert_eq!(brep_val["anchors"].as_array().unwrap().len(), 4);
        assert_eq!(brep_val["curve_edges"].as_array().unwrap().len(), 4);

        let sa_val = call_json_ffi(
            garment_pattern_set_edge_seam_allowance,
            &serde_json::json!({
                "panel": brep_val,
                "edge_name": "right",
                "allowance_mm": 15.0
            }),
        );
        assert_eq!(sa_val["outer_loop"], brep_val["outer_loop"]);
        let cut_val = call_json_ffi(
            garment_pattern_compute_cut_loop,
            &serde_json::json!({ "panel": sa_val }),
        );
        assert!(cut_val["cut_loop"].as_array().unwrap().len() >= 4);

        let tess_val = call_json_ffi(
            garment_pattern_tessellate_brep,
            &serde_json::json!({ "panel": sa_val, "chord_tol_m": 0.001 }),
        );
        assert!(tess_val["outer_loop"].as_array().unwrap().len() >= 4);

        // 2. Add notch + sync_seam_anchors_from_notches
        let notched_l = call_json_ffi(
            garment_pattern_add_notch,
            &serde_json::json!({
                "panel": sq,
                "notch": { "id": "waist_n", "edge": "right", "u": 0.5, "depth_mm": 4.0, "width_mm": 3.0, "count": 1, "shape": "v_notch" }
            }),
        );
        let notched_r = call_json_ffi(
            garment_pattern_add_notch,
            &serde_json::json!({
                "panel": sample_square_panel("bodice_r"),
                "notch": { "id": "waist_n", "edge": "left", "u": 0.5, "depth_mm": 4.0, "width_mm": 3.0, "count": 1, "shape": "v_notch" }
            }),
        );
        let sync_val = call_json_ffi(
            garment_seam_sync_anchors_from_notches,
            &serde_json::json!({
                "seam": {
                    "id": "center_seam",
                    "side_m": [{ "panel": "bodice_l", "edge": "right", "t0": 0.0, "t1": 1.0 }],
                    "side_n": [{ "panel": "bodice_r", "edge": "left", "t0": 0.0, "t1": 1.0 }]
                },
                "panels": [notched_l, notched_r]
            }),
        );
        assert!(sync_val["anchors_synced"].as_u64().unwrap() >= 1);

        // 3. Cut by polyline + garment_seam_remap_after_edit
        let poly_cut = call_json_ffi(
            garment_pattern_cut_by_polyline,
            &serde_json::json!({
                "panel": sq,
                "polyline": [[0.10, -0.05], [0.10, 0.10], [0.10, 0.25]],
                "new_id_a": "bodice_l_a",
                "new_id_b": "bodice_l_b",
                "seam_id": "princess_cut",
                "sew": true
            }),
        );
        assert_eq!(poly_cut["panel_a"]["id"], "bodice_l_a");
        assert_eq!(poly_cut["panel_b"]["id"], "bodice_l_b");
        let remapped = call_json_ffi(
            garment_seam_remap_after_edit,
            &serde_json::json!({
                "seams": [{
                    "id": "side_seam",
                    "side_m": [{ "panel": "bodice_l", "edge": "right", "t0": 0.0, "t1": 1.0 }],
                    "side_n": [{ "panel": "bodice_r", "edge": "left", "t0": 0.0, "t1": 1.0 }]
                }],
                "elastics": [],
                "trims": [],
                "remap_report": poly_cut["remap_report"]
            }),
        );
        let mapped_panel = remapped["seams"][0]["side_m"][0]["panel"]
            .as_str()
            .unwrap();
        assert!(mapped_panel == "bodice_l_a" || mapped_panel == "bodice_l_b");

        // 4. Rigid Walk Pattern
        let walk_val = call_json_ffi(
            garment_pattern_walk_pattern,
            &serde_json::json!({
                "stationary": sq,
                "stat_edge": "right",
                "mobile": sample_square_panel("bodice_r"),
                "mob_edge": "left",
                "u_walk": 0.5
            }),
        );
        assert!(walk_val["contact_point"].is_array());
        assert_eq!(
            walk_val["transformed_mobile_loop"].as_array().unwrap().len(),
            4
        );

        // 4b. Symmetry linked-editing propagation
        let mut edited_l = sq.clone();
        edited_l.outer_loop[1][0] = 0.23;
        let sym_val = call_json_ffi(
            garment_pattern_propagate_symmetry,
            &serde_json::json!({
                "panels": [edited_l, sample_square_panel("bodice_r")],
                "seams": [],
                "edited_panel_id": "bodice_l",
                "links": [{
                    "id": "sym_lr",
                    "source_panel": "bodice_l",
                    "linked_panel": "bodice_r",
                    "relation": { "kind": "symmetric_mirror_x", "axis_x": 0.0 },
                    "mirror_seams": true
                }]
            }),
        );
        assert_eq!(sym_val["panels"].as_array().unwrap().len(), 2);
        assert!(sym_val["remap_report"].is_object());

        // 5. Internal dart + trace + convert to hole + pointwise grading + RUL roundtrip
        let idart = call_json_ffi(
            garment_pattern_add_internal_dart,
            &serde_json::json!({
                "panel": sq,
                "center_xy": [0.10, 0.10],
                "length_m": 0.08,
                "width_m": 0.02,
                "dart_id": "waist_dart"
            }),
        );
        assert_eq!(idart["dart_seam"]["side_m"][0]["target"], "internal_line");

        let mut with_box = sq.clone();
        with_box.internal_lines.push(InternalLine {
            id: "box_cutout".into(),
            points_2d: vec![
                [0.05, 0.05],
                [0.15, 0.05],
                [0.15, 0.15],
                [0.05, 0.15],
                [0.05, 0.05],
            ],
            fold_angle_deg: None,
            fold_strength: 0.0,
        });
        let traced = call_json_ffi(
            garment_pattern_trace_internal_shape,
            &serde_json::json!({
                "panel": with_box,
                "line_ids": ["box_cutout"],
                "new_panel_id": "pocket_traced"
            }),
        );
        assert_eq!(traced["id"], "pocket_traced");

        let holed = call_json_ffi(
            garment_pattern_convert_line_to_hole,
            &serde_json::json!({
                "panel": with_box,
                "line_id": "box_cutout"
            }),
        );
        assert_eq!(holed["holes"].as_array().unwrap().len(), 1);

        let graded = call_json_ffi(
            garment_pattern_grade_pointwise,
            &serde_json::json!({
                "panel": sq,
                "rules": [{ "anchor_or_vertex": "1", "dx_mm_per_size": 10.0, "dy_mm_per_size": 0.0 }],
                "size_steps": 2.0
            }),
        );
        assert!((graded["outer_loop"][1][0].as_f64().unwrap() - 0.22).abs() < 1e-4);

        let rul_exp = call_json_ffi(
            garment_pattern_export_rul,
            &serde_json::json!({
                "panel_id": "bodice_l",
                "table": {
                    "base_size": "M",
                    "sizes": ["S", "M", "L"],
                    "rules": [{ "anchor_or_vertex": "1", "dx_mm_per_size": 10.0, "dy_mm_per_size": -2.5 }]
                }
            }),
        );
        let rul_imp = call_json_ffi(
            garment_pattern_import_rul,
            &serde_json::json!({ "rul_text": rul_exp["rul"] }),
        );
        assert_eq!(rul_imp["base_size"], "M");
        assert_eq!(rul_imp["rules"].as_array().unwrap().len(), 1);

        // 6. Ruppert CDT mesh quality inspection
        let mut tri_panel = sample_square_panel("tri_sq");
        tri_panel.mesh_mode = MeshMode::Tri;
        tri_panel.particle_distance_mm = 25.0;
        let mq = call_json_ffi(
            garment_mesh_inspect_quality,
            &serde_json::json!({ "panel": tri_panel }),
        );
        assert!(mq["min_angle_deg"].as_f64().unwrap() >= 20.0);
        assert_eq!(mq["sliver_count_lt_10deg"].as_u64().unwrap(), 0);
    }

    #[test]
    fn v030_avbd_schur_paa_step_drape_and_adjoint_sensitivity_ffi() {
        let mut panel = sample_square_panel("cloth");
        panel.mesh_mode = MeshMode::Tri;
        panel.particle_distance_mm = 50.0;

        let pipe_req = serde_json::json!({
            "panels": [panel],
            "frames": 0,
            "pinned_vertices": [2, 3],
            "solver_params": {
                "substeps": 2,
                "enable_body_collision": false,
                "enable_self_collision": false
            }
        })
        .to_string();
        let c_pipe = CString::new(pipe_req).unwrap();
        let mut buf = vec![0u8; 65536];
        let mut out_len = 0usize;
        let mut handle: *mut GarmentSolverHandle = std::ptr::null_mut();

        unsafe {
            let rc = garment_solver_create(
                c_pipe.as_ptr(),
                &mut handle,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            );
            assert_eq!(rc, GarmentStatus::Ok as i32);
            assert!(!handle.is_null());

            // Configure SolverConfigV3 (AvbdSchurPaa + BarrierFilteredThickness + CubicInexactI5 + adjoint)
            let cfg_json = CString::new(
                serde_json::json!({
                    "paradigm": "avbd_schur_paa",
                    "contact_mode": "barrier_filtered_thickness",
                    "strain_model": "cubic_inexact_i5",
                    "avbd_iters": 8,
                    "schur_relaxation": 0.65,
                    "paa_period_k": 4,
                    "paa_history_m": 4,
                    "chebyshev_rho": 0.90,
                    "i5_strain_weight": 25000.0,
                    "barrier_dhat_mm": 2.5,
                    "barrier_eta_mm": 0.6,
                    "long_range_sigma_mm": 15.0,
                    "enable_adjoint": true
                })
                .to_string(),
            )
            .unwrap();
            assert_eq!(
                garment_solver_set_config_v3(handle, cfg_json.as_ptr()),
                GarmentStatus::Ok as i32
            );

            // Single v3 step + multi-frame drape
            let mut diag = DiagnosticsPod::default();
            assert_eq!(
                garment_solver_step_v3(handle, &mut diag),
                GarmentStatus::Ok as i32
            );
            assert!(diag.max_strain_pct.is_finite());

            assert_eq!(
                garment_solver_drape_v3(handle, 4, &mut diag),
                GarmentStatus::Ok as i32
            );
            assert!(diag.solve_time_ms.is_finite());

            // Adjoint sensitivity against shifted target positions
            let nv = mrelay_solver_num_verts(handle);
            let p_ptr = mrelay_solver_positions_ptr(handle);
            let cur_pos = std::slice::from_raw_parts(p_ptr, nv * 3);
            let mut target_pos = cur_pos.to_vec();
            for i in 0..nv {
                target_pos[i * 3 + 1] -= 0.03; // pull target downward by 3 cm
            }
            let weights = vec![1.0_f32; nv];
            let rc_adj = garment_solver_adjoint_sensitivity(
                handle,
                target_pos.as_ptr(),
                weights.as_ptr(),
                nv,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            );
            assert_eq!(rc_adj, GarmentStatus::Ok as i32);
            let adj: AdjointSensitivityReport = serde_json::from_slice(&buf[..out_len]).unwrap();
            assert!(adj.loss.is_finite() && adj.loss > 0.0);
            assert!(adj.d_loss_d_stretch_warp.is_finite());
            assert!(adj.d_loss_d_density_gsm.is_finite());
            assert!(adj.d_loss_d_pattern_scale_u.is_finite());
            assert!(
                adj.d_loss_d_stretch_warp.abs() > 0.0
                    || adj.d_loss_d_density_gsm.abs() > 0.0
                    || adj.d_loss_d_pattern_scale_u.abs() > 0.0,
                "at least one adjoint sensitivity gradient should be non-zero"
            );

            // Negative check: NaN in target positions
            target_pos[0] = f32::NAN;
            assert_eq!(
                garment_solver_adjoint_sensitivity(
                    handle,
                    target_pos.as_ptr(),
                    std::ptr::null(),
                    nv,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len,
                ),
                GarmentStatus::NonFiniteInput as i32
            );

            garment_solver_destroy(handle);
        }
    }

    #[test]
    fn v040_md_core_pattern_heal_autosew_uv_thick_obj_and_pipeline_ffi() {
        // 1. Dirty DXF healing via garment_pattern_heal_dxf_json (loose LINEs in inches, CW + gap)
        let dirty_dxf = "\
0
SECTION
2
ENTITIES
0
LINE
8
MY_CUSTOM_CUT
10
0.0
20
0.0
11
0.0
21
12.0
0
LINE
8
MY_CUSTOM_CUT
10
0.0
20
12.0
11
10.0
21
12.0
0
LINE
8
MY_CUSTOM_CUT
10
10.0
20
12.0
11
10.0
21
0.0
0
LINE
8
MY_CUSTOM_CUT
10
10.0
20
0.0
11
0.02
21
0.0
0
ENDSEC
0
EOF
";
        let healed = call_json_ffi(
            garment_pattern_heal_dxf_json,
            &serde_json::json!({ "dxf_text": dirty_dxf, "rdp_eps_mm": 0.5 }),
        );
        assert_eq!(healed["panels"].as_array().unwrap().len(), 1);
        assert_eq!(healed["report"]["inferred_unit"], "inch");
        assert!(healed["report"]["fixed_winding_count"].as_u64().unwrap() >= 1);

        // 2. Layer Clone via mrelay_pattern_op_json (op = "layer_clone")
        let sq = sample_square_panel("shell_front");
        let cloned = call_json_ffi(
            mrelay_pattern_op_json,
            &serde_json::json!({
                "op": "layer_clone",
                "panel": sq,
                "offset_direction": "under",
                "new_id": "lining_front"
            }),
        );
        assert_eq!(cloned["id"], "lining_front");
        assert_eq!(cloned["layer"], -1);

        // 3. Auto-Infer Seams + Check Sewing Lengths (25.4 mm alert)
        let mut p_front = sample_square_panel("bodice_front");
        p_front.named_edges[1].name = "side_seam".into();
        let mut p_back = sample_square_panel("bodice_back");
        p_back.named_edges[3].name = "side_seam".into();
        let auto_rep = call_json_ffi(
            garment_seam_auto_infer_json,
            &serde_json::json!({
                "panels": [p_front, p_back],
                "length_tol_pct": 0.15
            }),
        );
        assert!(
            !auto_rep["inferred_seams"].as_array().unwrap().is_empty(),
            "auto_infer_seams should infer matching side_seam"
        );

        let mut p_tall = sample_square_panel("tall_back");
        p_tall.outer_loop = vec![[0.0, 0.0], [0.20, 0.0], [0.20, 0.25], [0.0, 0.25]];
        p_tall.named_edges[3].name = "side_seam".into();
        let audit = call_json_ffi(
            garment_seam_check_lengths_json,
            &serde_json::json!({
                "panels": [p_front, p_tall],
                "seams": [{
                    "id": "bad_side",
                    "side_m": [{ "panel": "bodice_front", "edge": "side_seam", "t0": 0.0, "t1": 1.0 }],
                    "side_n": [{ "panel": "tall_back", "edge": "side_seam", "t0": 0.0, "t1": 1.0 }]
                }],
                "threshold_mm": 25.4
            }),
        );
        assert_eq!(audit["alerts"].as_array().unwrap().len(), 1);
        assert!(audit["alerts"][0]["diff_mm"].as_f64().unwrap() > 40.0);

        // 4. 0-1 UV Packing
        let uv_pack = call_json_ffi(
            garment_uv_pack_json,
            &serde_json::json!({
                "panels": [sample_square_panel("p1"), sample_square_panel("p2")],
                "margin": 0.02
            }),
        );
        assert_eq!(uv_pack["panel_uvs"].as_array().unwrap().len(), 2);
        assert!(uv_pack["utilization"].as_f64().unwrap() > 0.2);

        // 5. Topstitch Polylines
        let ts = call_json_ffi(
            garment_topstitch_polylines_json,
            &serde_json::json!({
                "panel": sample_square_panel("p_ts"),
                "spec": {
                    "id": "ts1",
                    "panel_id": "p_ts",
                    "edge_name": "top",
                    "offset_mm": 6.0,
                    "stitch_length_mm": 10.0,
                    "rows": 2,
                    "row_spacing_mm": 5.0,
                    "color_hex": "#D4AF37"
                }
            }),
        );
        assert!(ts["dash_count"].as_u64().unwrap() >= 6);
        assert_eq!(ts["color_hex"], "#D4AF37");

        // 6. Watertight Thick OBJ Export
        let thick = call_json_ffi(
            garment_mesh_export_thick_obj,
            &serde_json::json!({
                "verts": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]],
                "tris": [[0, 1, 2], [0, 2, 3]],
                "panel_ids": ["p1"],
                "panel_vertex_offsets": [0],
                "panel_thickness_mm": [2.0],
                "uvs": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            }),
        );
        let obj_str = thick["obj"].as_str().unwrap();
        assert!(obj_str.contains("v ") && obj_str.contains("f "));
        assert!(thick["byte_len"].as_u64().unwrap() > 100);

        // 7. Full PipelineRequest with MD core Pin + SteamZone + Zipper + Custom OBJ Avatar
        let pipe = call_json_ffi(
            mrelay_garment_run_pipeline_json,
            &serde_json::json!({
                "panels": [sample_square_panel("p_md")],
                "pins": [{
                    "id": "pin_tl",
                    "group": "top",
                    "panel_id": "p_md",
                    "uv": [0.0, 0.20],
                    "target_xyz": [0.0, 0.20, 0.0],
                    "stiffness": 1.0,
                    "enabled": true
                }],
                "steam_zones": [{
                    "id": "st_center",
                    "panel_id": "p_md",
                    "center_uv": [0.10, 0.10],
                    "radius_mm": 60.0,
                    "shrinkage": 0.90,
                    "hardness": 0.5
                }],
                "frames": 3,
                "solver_params": {
                    "substeps": 2,
                    "enable_body_collision": false,
                    "enable_self_collision": false
                }
            }),
        );
        assert!(pipe["positions_3d"].as_array().unwrap().len() >= 16);
    }
}

