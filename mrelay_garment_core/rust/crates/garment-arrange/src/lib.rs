use garment_ir::{
    ArrangeSpecV2, BoundingVolume, BvGroup, EdgeRef, ReverseMode, SeamSpecV2, SeamType,
    SublayerOrder, SuperimposeMode,
};
use garment_mesh::PanelMesh;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum ArrangeError {
    #[error("avatar mesh is empty or degenerate")]
    EmptyAvatar,
    #[error("bounding volume group '{0:?}' not found")]
    MissingBv(BvGroup),
    #[error("superimpose/clone target panel '{0}' not arranged yet")]
    MissingTargetPanel(String),
}

/// Fit the 7 anatomical elliptic-cylinder Bounding Volumes (Torso, Neck, Pelvis, ArmL/R, LegL/R)
/// directly from an avatar 3D mesh (Y-up meters, facing +Z).
pub fn fit_bounding_volumes(avatar_verts: &[[f32; 3]]) -> Result<HashMap<BvGroup, BoundingVolume>, ArrangeError> {
    if avatar_verts.len() < 8 {
        return Err(ArrangeError::EmptyAvatar);
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut cx = 0.0_f32;
    let mut cz = 0.0_f32;
    for &v in avatar_verts {
        min_y = min_y.min(v[1]);
        max_y = max_y.max(v[1]);
        cx += v[0];
        cz += v[2];
    }
    let h = max_y - min_y;
    if !h.is_finite() || h < 0.2 {
        return Err(ArrangeError::EmptyAvatar);
    }
    cx /= avatar_verts.len() as f32;
    cz /= avatar_verts.len() as f32;

    let fit_slice = |group: BvGroup,
                     y0_frac: f32,
                     y1_frac: f32,
                     x_filter: fn(f32, f32) -> bool,
                     fallback_rx: f32,
                     fallback_rz: f32|
     -> BoundingVolume {
        let y0 = min_y + y0_frac * h;
        let y1 = min_y + y1_frac * h;
        let pts: Vec<[f32; 3]> = avatar_verts
            .iter()
            .copied()
            .filter(|v| v[1] >= y0 && v[1] <= y1 && x_filter(v[0], cx))
            .collect();
        if pts.len() < 4 {
            return BoundingVolume {
                group,
                center: [cx, 0.5 * (y0 + y1), cz],
                axis: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                forward: [0.0, 0.0, 1.0],
                height: (y1 - y0).max(0.05),
                rx: fallback_rx,
                rz: fallback_rz,
            };
        }
        let mut mx = 0.0_f32;
        let mut my = 0.0_f32;
        let mut mz = 0.0_f32;
        for &p in &pts {
            mx += p[0];
            my += p[1];
            mz += p[2];
        }
        let inv = 1.0 / pts.len() as f32;
        mx *= inv;
        my *= inv;
        mz *= inv;
        let mut rx = 0.0_f32;
        let mut rz = 0.0_f32;
        for &p in &pts {
            rx = rx.max((p[0] - mx).abs());
            rz = rz.max((p[2] - mz).abs());
        }
        BoundingVolume {
            group,
            center: [mx, my, mz],
            axis: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            height: (y1 - y0).max(0.05),
            rx: rx.max(fallback_rx * 0.5),
            rz: rz.max(fallback_rz * 0.5),
        }
    };

    let mut bvs = HashMap::new();
    bvs.insert(
        BvGroup::Torso,
        fit_slice(BvGroup::Torso, 0.56, 0.82, |x, c| (x - c).abs() < 0.22, 0.16, 0.12),
    );
    bvs.insert(
        BvGroup::Neck,
        fit_slice(BvGroup::Neck, 0.82, 0.88, |x, c| (x - c).abs() < 0.10, 0.06, 0.06),
    );
    bvs.insert(
        BvGroup::Pelvis,
        fit_slice(BvGroup::Pelvis, 0.45, 0.58, |x, c| (x - c).abs() < 0.24, 0.18, 0.13),
    );
    bvs.insert(
        BvGroup::ArmL,
        fit_slice(BvGroup::ArmL, 0.50, 0.82, |x, c| x > c + 0.18, 0.055, 0.055),
    );
    bvs.insert(
        BvGroup::ArmR,
        fit_slice(BvGroup::ArmR, 0.50, 0.82, |x, c| x < c - 0.18, 0.055, 0.055),
    );
    bvs.insert(
        BvGroup::LegL,
        fit_slice(BvGroup::LegL, 0.05, 0.47, |x, c| x >= c, 0.085, 0.085),
    );
    bvs.insert(
        BvGroup::LegR,
        fit_slice(BvGroup::LegR, 0.05, 0.47, |x, c| x < c, 0.085, 0.085),
    );

    Ok(bvs)
}

/// Arrange a 2D `PanelMesh` onto 3D coordinates using MD-style `BvWrap`, `Superimpose`, or `Manual`.
/// Preserves exact arc length along horizontal wrap direction so panels start stretch-free.
pub fn arrange_panel(
    mesh: &mut PanelMesh,
    spec: &ArrangeSpecV2,
    bvs: &HashMap<BvGroup, BoundingVolume>,
    arranged_panels: &HashMap<String, PanelMesh>,
    default_offset_m: f32,
) -> Result<(), ArrangeError> {
    if mesh.uv.is_empty() {
        return Ok(());
    }
    let mut u_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    for &[u, v] in &mesh.uv {
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);

    match spec {
        ArrangeSpecV2::BvWrap {
            group,
            h_norm,
            theta_deg,
            offset_mm,
            curvature_ratio,
        } => {
            let bv = bvs.get(group).ok_or(ArrangeError::MissingBv(*group))?;
            let off_m = offset_mm * 1e-3;
            let rx = bv.rx + off_m;
            let rz = bv.rz + off_m;
            let r_eff = (0.5 * (rx + rz)).max(0.02);
            let theta0 = theta_deg.to_radians();
            let y0 = bv.center[1] + (h_norm.clamp(0.0, 1.0) - 0.5) * bv.height;
            let curv = curvature_ratio.clamp(0.0, 1.0);

            for (i, &[u, v]) in mesh.uv.iter().enumerate() {
                let du = u - u_mid;
                let dv = v - v_mid;
                // Arc-length-preserving cylindrical wrap blended with tangent plane by curvature_ratio
                let dtheta = (du / r_eff) * curv;
                let theta = theta0 + dtheta;
                let s = theta.sin();
                let c = theta.cos();
                let tangent_extra = du * (1.0 - curv);

                let px = bv.center[0] + rx * s + tangent_extra * c;
                let pz = bv.center[2] + rz * c - tangent_extra * s;
                let py = y0 + dv;
                mesh.pos_3d[i] = [px, py, pz];
            }
        }
        ArrangeSpecV2::Superimpose {
            target_panel,
            mode,
            offset_mm,
        } => {
            let target = arranged_panels
                .get(target_panel)
                .ok_or_else(|| ArrangeError::MissingTargetPanel(target_panel.clone()))?;
            let off = offset_mm.map(|m| m * 1e-3).unwrap_or(default_offset_m);
            let (t_center, t_normal, t_tangent) = panel_frame(target);

            let shift = match mode {
                SuperimposeMode::Over => [t_normal[0] * off, t_normal[1] * off, t_normal[2] * off],
                SuperimposeMode::Under => [-t_normal[0] * off, -t_normal[1] * off, -t_normal[2] * off],
                SuperimposeMode::Side => {
                    let side_dist = (u_max - u_min) + off;
                    [t_tangent[0] * side_dist, t_tangent[1] * side_dist, t_tangent[2] * side_dist]
                }
            };
            let bitangent = cross(t_normal, t_tangent);
            for (i, &[u, v]) in mesh.uv.iter().enumerate() {
                let du = u - u_mid;
                let dv = v - v_mid;
                mesh.pos_3d[i] = [
                    t_center[0] + shift[0] + du * t_tangent[0] + dv * bitangent[0],
                    t_center[1] + shift[1] + du * t_tangent[1] + dv * bitangent[1],
                    t_center[2] + shift[2] + du * t_tangent[2] + dv * bitangent[2],
                ];
            }
        }
        ArrangeSpecV2::LayerClone {
            source_panel,
            mode,
            ..
        } => {
            let src = arranged_panels
                .get(source_panel)
                .ok_or_else(|| ArrangeError::MissingTargetPanel(source_panel.clone()))?;
            let (_, n, _) = panel_frame(src);
            let sign = match mode {
                SuperimposeMode::Over => 1.0_f32,
                SuperimposeMode::Under => -1.0_f32,
                SuperimposeMode::Side => 0.0_f32,
            };
            let count = mesh.pos_3d.len().min(src.pos_3d.len());
            for i in 0..count {
                mesh.pos_3d[i] = [
                    src.pos_3d[i][0] + sign * default_offset_m * n[0],
                    src.pos_3d[i][1] + sign * default_offset_m * n[1],
                    src.pos_3d[i][2] + sign * default_offset_m * n[2],
                ];
            }
        }
        ArrangeSpecV2::Manual {
            translation,
            rotation_euler_deg,
        } => {
            let rx = rotation_euler_deg[0].to_radians();
            let ry = rotation_euler_deg[1].to_radians();
            let rz = rotation_euler_deg[2].to_radians();
            let (sx, cx) = rx.sin_cos();
            let (sy, cy) = ry.sin_cos();
            let (sz, cz) = rz.sin_cos();
            for (i, &[u, v]) in mesh.uv.iter().enumerate() {
                let mut p = [u - u_mid, v - v_mid, 0.0_f32];
                // Rz * Ry * Rx
                p = [p[0], cx * p[1] - sx * p[2], sx * p[1] + cx * p[2]];
                p = [cy * p[0] + sy * p[2], p[1], -sy * p[0] + cy * p[2]];
                p = [cz * p[0] - sz * p[1], sz * p[0] + cz * p[1], p[2]];
                mesh.pos_3d[i] = [
                    p[0] + translation[0],
                    p[1] + translation[1],
                    p[2] + translation[2],
                ];
            }
        }
    }
    Ok(())
}

/// Generate a MD `Layer Clone (Over/Under)` mesh and automatic `Turned` perimeter seams + `Sublayer`.
pub fn layer_clone_panel(
    source: &PanelMesh,
    clone_id: &str,
    mode: SuperimposeMode,
    offset_m: f32,
    turned_seam: bool,
) -> (PanelMesh, Vec<SeamSpecV2>) {
    let mut cloned = source.clone();
    cloned.panel_id = clone_id.to_string();
    cloned.layer = match mode {
        SuperimposeMode::Over => source.layer + 1,
        SuperimposeMode::Under => source.layer - 1,
        SuperimposeMode::Side => source.layer,
    };
    let (_, n, _) = panel_frame(source);
    let sign = match mode {
        SuperimposeMode::Over => 1.0_f32,
        SuperimposeMode::Under => -1.0_f32,
        SuperimposeMode::Side => 0.0_f32,
    };
    for p in &mut cloned.pos_3d {
        p[0] += sign * offset_m * n[0];
        p[1] += sign * offset_m * n[1];
        p[2] += sign * offset_m * n[2];
    }

    let mut seams = Vec::new();
    if turned_seam {
        let sublayer = match mode {
            SuperimposeMode::Over => SublayerOrder::Front,
            SuperimposeMode::Under => SublayerOrder::Back,
            SuperimposeMode::Side => SublayerOrder::Auto,
        };
        for edge_name in source.named_edge_verts.keys() {
            seams.push(SeamSpecV2 {
                id: format!("clone_{}_{}_{}", source.panel_id, clone_id, edge_name),
                side_m: vec![EdgeRef {
                    panel: source.panel_id.clone(),
                    edge: edge_name.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                }],
                side_n: vec![EdgeRef {
                    panel: clone_id.to_string(),
                    edge: edge_name.clone(),
                    t0: 0.0,
                    t1: 1.0,
                    ..Default::default()
                }],
                reverse: ReverseMode::Forward,
                anchors: vec![],
                seam_type: SeamType::Turned,
                fold_angle_deg: 0.0,
                fold_strength: 85.0,
                tension: None,
                sublayer,
                tape: None,
                weld: true,
                add_bend_across_weld: true,
                compliance: 1e-5,
            });
        }
    }
    (cloned, seams)
}

fn panel_frame(mesh: &PanelMesh) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let mut c = [0.0_f32; 3];
    for &p in &mesh.pos_3d {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let inv = 1.0 / (mesh.pos_3d.len().max(1) as f32);
    c[0] *= inv;
    c[1] *= inv;
    c[2] *= inv;

    let mut n = [0.0_f32; 3];
    for &[a, b, d] in &mesh.triangles {
        let pa = mesh.pos_3d[a as usize];
        let pb = mesh.pos_3d[b as usize];
        let pd = mesh.pos_3d[d as usize];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pd[0] - pa[0], pd[1] - pa[1], pd[2] - pa[2]];
        let cr = cross(e1, e2);
        n[0] += cr[0];
        n[1] += cr[1];
        n[2] += cr[2];
    }
    let n = normalize_or(n, [0.0, 0.0, 1.0]);
    let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize_or(cross(up, n), [1.0, 0.0, 0.0]);
    (c, n, t)
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-8 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{MeshMode, NamedEdge, PanelSpecV2};
    use garment_mesh::mesh_panel;

    fn synthetic_avatar() -> Vec<[f32; 3]> {
        let mut pts = Vec::new();
        for iy in 0..40 {
            let y = iy as f32 * (1.70 / 39.0);
            for ia in 0..16 {
                let a = ia as f32 * std::f32::consts::TAU / 16.0;
                let (rx, rz) = if y > 0.95 && y < 1.40 {
                    (0.16, 0.11)
                } else if y >= 1.40 {
                    (0.06, 0.06)
                } else {
                    (0.17, 0.12)
                };
                pts.push([rx * a.sin(), y, rz * a.cos()]);
            }
        }
        pts
    }

    #[test]
    fn bv_fit_wrap_superimpose_and_layer_clone() {
        let avatar = synthetic_avatar();
        let bvs = fit_bounding_volumes(&avatar).unwrap();
        assert_eq!(bvs.len(), 7);
        let torso = &bvs[&BvGroup::Torso];
        assert!((torso.rx - 0.16).abs() < 0.03);

        let spec = PanelSpecV2 {
            id: "front_bodice".into(),
            fabric: "cotton_poplin".into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: 25.0,
            mesh_mode: MeshMode::Tri,
            outer_loop: vec![[0.0, 0.0], [0.24, 0.0], [0.24, 0.35], [0.0, 0.35]],
            named_edges: vec![NamedEdge { name: "side".into(), vertex_indices: vec![1, 2] }],
            holes: vec![],
            internal_lines: vec![],
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
            ..Default::default()
        };
        let mut front = mesh_panel(&spec).unwrap();
        arrange_panel(
            &mut front,
            &ArrangeSpecV2::BvWrap {
                group: BvGroup::Torso,
                h_norm: 0.5,
                theta_deg: 0.0,
                offset_mm: 10.0,
                curvature_ratio: 1.0,
            },
            &bvs,
            &HashMap::new(),
            0.003,
        )
        .unwrap();

        // All wrapped vertices must stay strictly outside the torso BV surface
        for &p in &front.pos_3d {
            let norm_r = ((p[0] - torso.center[0]) / torso.rx).hypot((p[2] - torso.center[2]) / torso.rz);
            assert!(norm_r > 1.02, "wrapped vertex penetrated BV: norm_r={norm_r}");
        }

        // LayerClone Under creates lining with layer=-1 and automatic Turned seam
        let (lining, seams) = layer_clone_panel(&front, "front_lining", SuperimposeMode::Under, 0.003, true);
        assert_eq!(lining.layer, -1);
        assert_eq!(seams.len(), 1);
        assert_eq!(seams[0].seam_type, SeamType::Turned);
        assert_eq!(seams[0].sublayer, SublayerOrder::Back);
    }
}
