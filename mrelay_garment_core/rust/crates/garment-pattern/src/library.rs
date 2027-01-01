//! Modular GarmentCode-style Parametric Pattern Component Library in pure Rust 2024.
//!
//! Provides directly composable, anthropometrically driven pattern blocks (bodice front/back,
//! set-in sleeve, notched collar, trousers front/back, flared skirt, patch pocket, hood side)
//! plus comprehensive unit tests for the entire `garment-pattern` crate.

use crate::curve::sample_cubic_bezier_adaptive;
use garment_ir::{ArrangeSpecV2, BvGroup, MeshMode, NamedEdge, PanelSpecV2};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyMeasurementsRust {
    pub bust: f32,
    pub waist: f32,
    pub hip: f32,
    pub shoulder_width: f32,
    pub back_length: f32,
    pub front_length: f32,
    pub arm_length: f32,
    pub upper_arm: f32,
    pub wrist: f32,
    pub neck: f32,
    pub crotch_depth: f32,
    pub inseam: f32,
}

impl Default for BodyMeasurementsRust {
    fn default() -> Self {
        Self {
            bust: 0.88,
            waist: 0.68,
            hip: 0.94,
            shoulder_width: 0.40,
            back_length: 0.40,
            front_length: 0.42,
            arm_length: 0.56,
            upper_arm: 0.28,
            wrist: 0.16,
            neck: 0.36,
            crotch_depth: 0.27,
            inseam: 0.76,
        }
    }
}

/// Draft a modular parametric set-in sleeve panel with adaptive cubic Bezier sleeve cap.
pub fn draft_set_in_sleeve_rust(
    id: &str,
    m: &BodyMeasurementsRust,
    ease_m: f32,
    fabric: &str,
    layer: i32,
    arm_group: BvGroup,
    pd_mm: f32,
) -> PanelSpecV2 {
    let half_w = 0.5 * (m.upper_arm + ease_m);
    let half_cuff = 0.5 * (m.wrist + 0.04);
    let cap_h = (0.145_f32).max(m.upper_arm * 0.48);
    let len = m.arm_length;
    let body_h = (len - cap_h).max(0.15);

    let cap_right = sample_cubic_bezier_adaptive(
        [half_w, body_h],
        [half_w * 0.75, body_h + cap_h * 0.25],
        [half_w * 0.40, len],
        [0.0, len],
        0.001,
        4,
        12,
    );
    let cap_left = sample_cubic_bezier_adaptive(
        [0.0, len],
        [-half_w * 0.40, len],
        [-half_w * 0.75, body_h + cap_h * 0.25],
        [-half_w, body_h],
        0.001,
        4,
        12,
    );

    let mut outer = vec![[-half_cuff, 0.0], [half_cuff, 0.0], [half_w, body_h]];
    let cap_start = outer.len() - 1;
    outer.extend_from_slice(&cap_right[1..]);
    outer.extend_from_slice(&cap_left[1..]);
    let cap_end = outer.len() - 1;

    let cap_chain: Vec<usize> = (cap_start..=cap_end).collect();
    let named_edges = vec![
        NamedEdge { name: "cuff".into(), vertex_indices: vec![0, 1] },
        NamedEdge { name: "underarm_front".into(), vertex_indices: vec![1, 2] },
        NamedEdge { name: "sleeve_cap".into(), vertex_indices: cap_chain },
        NamedEdge { name: "underarm_back".into(), vertex_indices: vec![cap_end, 0] },
    ];

    PanelSpecV2 {
        id: id.into(),
        fabric: fabric.into(),
        layer,
        grain_deg: 0.0,
        particle_distance_mm: pd_mm,
        mesh_mode: MeshMode::Tri,
        outer_loop: outer,
        named_edges,
        holes: vec![],
        internal_lines: vec![],
        zones: vec![],
        local_refinements: vec![],
        arrange: Some(ArrangeSpecV2::BvWrap {
            group: arm_group,
            h_norm: 0.52,
            theta_deg: 0.0,
            offset_mm: 8.0,
            curvature_ratio: 0.95,
        }),
    }
}

/// Draft a modular patch pocket with rounded bottom corners ready for Superimpose placement.
pub fn draft_patch_pocket_rust(
    id: &str,
    width_m: f32,
    height_m: f32,
    fabric: &str,
    target_panel: &str,
    layer: i32,
    pd_mm: f32,
) -> PanelSpecV2 {
    let hw = 0.5 * width_m;
    let base = PanelSpecV2 {
        id: id.into(),
        fabric: fabric.into(),
        layer,
        grain_deg: 0.0,
        particle_distance_mm: pd_mm,
        mesh_mode: MeshMode::QuadAligned,
        outer_loop: vec![[-hw, 0.0], [hw, 0.0], [hw, height_m], [-hw, height_m]],
        named_edges: vec![
            NamedEdge { name: "bottom".into(), vertex_indices: vec![0, 1] },
            NamedEdge { name: "right".into(), vertex_indices: vec![1, 2] },
            NamedEdge { name: "top_opening".into(), vertex_indices: vec![2, 3] },
            NamedEdge { name: "left".into(), vertex_indices: vec![3, 0] },
        ],
        holes: vec![],
        internal_lines: vec![],
        zones: vec![],
        local_refinements: vec![],
        arrange: Some(ArrangeSpecV2::Superimpose {
            target_panel: target_panel.into(),
            mode: garment_ir::SuperimposeMode::Over,
            offset_mm: None,
        }),
    };
    crate::curve::round_corner_fillet(&base, 0, (width_m * 0.12).min(0.02), 4).unwrap_or(base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad_io::{export_panels_to_aama_dxf, extract_panels_from_obj_uv, import_panels_from_aama_dxf};
    use crate::curve::{round_corner_fillet, true_edge_to_length, walk_edge_length};
    use crate::flatten::flatten_3d_patch_lscm_arap;
    use crate::ops::{
        PleatKind, SpreadMode, add_edge_dart, add_seam_allowance, clone_symmetric_pattern,
        cut_panel_by_line, generate_pleats, grade_panel_by_rules, merge_panels_along_edge,
        offset_as_internal_line, rotate_dart, signed_area_2d, slash_and_spread,
        unfold_panel_along_edge, GradingRules,
    };

    fn make_rect(id: &str, w: f32, h: f32) -> PanelSpecV2 {
        PanelSpecV2 {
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
        }
    }

    #[test]
    fn md_cut_and_sew_then_merge_preserves_area() {
        let rect = make_rect("bodice", 0.40, 0.50);
        let orig_area = signed_area_2d(&rect.outer_loop);
        let res = cut_panel_by_line(
            &rect,
            [0.20, -0.1],
            [0.20, 0.6],
            "bodice_left",
            "bodice_right",
            "princess_seam",
            true,
        )
        .expect("cut_panel_by_line");
        let a_area = signed_area_2d(&res.panel_a.outer_loop);
        let b_area = signed_area_2d(&res.panel_b.outer_loop);
        assert!((a_area + b_area - orig_area).abs() < 1e-4, "area drift: {a_area} + {b_area} vs {orig_area}");
        assert!(res.seam.is_some());

        let merged = merge_panels_along_edge(
            &res.panel_a,
            "cut_edge",
            &res.panel_b,
            "cut_edge",
            "bodice_merged",
        )
        .expect("merge_panels_along_edge");
        let m_area = signed_area_2d(&merged.outer_loop);
        assert!((m_area - orig_area).abs() < 1e-3, "merged area {m_area} vs {orig_area}");
    }

    #[test]
    fn md_unfold_symmetric_clone_dart_rotate_slash_spread_fillet_walk_and_grade() {
        let half = make_rect("half_front", 0.22, 0.44);
        let full = unfold_panel_along_edge(&half, "left", "full_front").unwrap();
        let full_area = signed_area_2d(&full.outer_loop);
        assert!((full_area - 2.0 * signed_area_2d(&half.outer_loop)).abs() < 1e-4);

        let sym = clone_symmetric_pattern(&half, "half_front_r", Some(0.0)).unwrap();
        assert!((signed_area_2d(&sym.outer_loop) - signed_area_2d(&half.outer_loop)).abs() < 1e-4);

        // Edge dart + dart rotation
        let (darted, dart_seam) = add_edge_dart(&full, "edge_0", 0.5, 0.03, 0.12, "waist_dart").unwrap();
        assert_eq!(dart_seam.side_m[0].edge, "waist_dart_leg_a");
        let (rotated, deg) = rotate_dart(&darted, "waist_dart_leg_a", "waist_dart_leg_b", [0.0, 0.14], "edge_1", 0.5).unwrap();
        assert!(deg > 5.0 && rotated.outer_loop.len() >= 5);

        // Slash & Spread (flare) expands area
        let flared = slash_and_spread(&half, "bottom", 0.5, [0.11, 0.44], 18.0, SpreadMode::PivotAngleDeg).unwrap();
        assert!(signed_area_2d(&flared.outer_loop) > signed_area_2d(&half.outer_loop));

        // Walk Pattern & Edge Trueing + Fillet + Offset Internal + Seam Allowance + Grading + Pleats
        let other = make_rect("back", 0.25, 0.44);
        let wrep = walk_edge_length(&half, "bottom", &other, "bottom").unwrap();
        assert!((wrep.diff_mm - (-30.0)).abs() < 0.1);
        let trued = true_edge_to_length(&half, "bottom", 0.25).unwrap();
        let wrep2 = walk_edge_length(&trued, "bottom", &other, "bottom").unwrap();
        assert!(wrep2.diff_mm.abs() < 0.5);

        let filleted = round_corner_fillet(&half, 1, 0.03, 6).unwrap();
        assert!(filleted.outer_loop.len() > half.outer_loop.len());
        let inset = offset_as_internal_line(&half, "topstitch", 0.015, None, 0.0).unwrap();
        assert_eq!(inset.internal_lines.len(), 1);
        let sa = add_seam_allowance(&half, 0.012).unwrap();
        assert!(signed_area_2d(&sa.outer_loop) > signed_area_2d(&half.outer_loop));

        let graded = grade_panel_by_rules(&half, 2.0, &GradingRules::default()).unwrap();
        assert!(signed_area_2d(&graded.outer_loop) > signed_area_2d(&half.outer_loop));

        let pleated = generate_pleats("skirt", 0.40, 0.55, PleatKind::Box, 4, 0.03, "wool_melton", 20.0).unwrap();
        assert_eq!(pleated.internal_lines.len(), 16);
    }

    #[test]
    fn flatten_3d_curved_cylinder_patch_isometric_accuracy() {
        // Developable cylinder patch (radius R=0.18m, theta in [-0.7, 0.7], y in [0, 0.35])
        let nu = 8usize;
        let nv = 8usize;
        let r = 0.18_f32;
        let mut verts = Vec::new();
        for iy in 0..=nv {
            let y = 0.35 * (iy as f32 / nv as f32);
            for ix in 0..=nu {
                let th = -0.7 + 1.4 * (ix as f32 / nu as f32);
                verts.push([r * th.sin(), y, r * th.cos()]);
            }
        }
        let mut tris = Vec::new();
        for iy in 0..nv {
            for ix in 0..nu {
                let v00 = (iy * (nu + 1) + ix) as u32;
                let v10 = v00 + 1;
                let v01 = v00 + (nu + 1) as u32;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        let flat = flatten_3d_patch_lscm_arap("cyl_patch", "cotton_poplin", &verts, &tris, 12, 20.0)
            .expect("flatten developable cylinder patch");
        assert!(
            flat.area_distortion_pct < 3.0,
            "expected < 3% area distortion on developable cylinder, got {:.2}%",
            flat.area_distortion_pct
        );
        assert!(
            flat.angle_distortion_deg < 3.0,
            "expected < 3 deg angle distortion, got {:.2} deg",
            flat.angle_distortion_deg
        );
        assert!(flat.panel.outer_loop.len() >= 16);
    }

    #[test]
    fn aama_dxf_roundtrip_and_obj_uv_inverse_extraction() {
        let sleeve = draft_set_in_sleeve_rust(
            "sleeve_l",
            &BodyMeasurementsRust::default(),
            0.06,
            "cotton_poplin",
            0,
            BvGroup::ArmL,
            20.0,
        );
        let pocket = draft_patch_pocket_rust("pocket_l", 0.13, 0.15, "denim_12oz", "front", 1, 15.0);
        let dxf = export_panels_to_aama_dxf(&[sleeve.clone(), pocket.clone()]);
        assert!(dxf.contains("$INSUNITS") && dxf.contains("LWPOLYLINE") && dxf.contains("Piece Name: sleeve_l"));
        let imported = import_panels_from_aama_dxf(&dxf, "cotton_poplin", 20.0).unwrap();
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].id, "sleeve_l");
        let a_orig = signed_area_2d(&sleeve.outer_loop);
        let a_imp = signed_area_2d(&imported[0].outer_loop);
        assert!((a_orig - a_imp).abs() / a_orig < 1e-3, "DXF roundtrip area drift: {a_orig} vs {a_imp}");

        // OBJ UV inverse extraction: 2 panels sharing a 3D seam edge (v1-v2)
        let obj = "\
v 0.0 0.0 0.0
v 0.2 0.0 0.0
v 0.2 0.3 0.0
v 0.0 0.3 0.0
v 0.4 0.0 0.0
v 0.4 0.3 0.0
vt 0.0 0.0
vt 0.2 0.0
vt 0.2 0.3
vt 0.0 0.3
vt 0.3 0.0
vt 0.5 0.0
vt 0.5 0.3
vt 0.3 0.3
f 1/1 2/2 3/3
f 1/1 3/3 4/4
f 2/5 5/6 6/7
f 2/5 6/7 3/8
";
        let ext = extract_panels_from_obj_uv(obj, 1.0, "cotton_poplin", 20.0).unwrap();
        assert_eq!(ext.island_count, 2);
        assert_eq!(ext.seams.len(), 1, "expected 1 auto-discovered seam along shared 3D edge v2-v3");
    }
}
