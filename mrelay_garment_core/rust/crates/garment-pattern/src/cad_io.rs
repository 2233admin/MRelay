//! Industrial CAD I/O in pure Rust:
//! 1. Bidirectional AAMA / ASTM D6673 `.dxf` Import & Export (layers 1, 7, 8, 11, 14, 19; mm units).
//! 2. OBJ UV Inverse 2D Pattern & Automatic Sewing Seam Extraction (`v` / `vt` / `f`).

use crate::PatternError;
use crate::ops::{clean_loop_ccw, point_in_poly_2d, signed_area_2d};
use garment_ir::{
    EdgeRef, InternalLine, MeshMode, NamedEdge, PanelSpecV2, ReverseMode, SeamSpecV2, SeamType,
    SublayerOrder,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Export `PanelSpecV2` list to an industrial AAMA / ASTM D6673 compliant ASCII `.dxf` string.
///
/// Standard AAMA/ASTM D6673 layers used:
/// - Layer `1`: Cut boundary (`LWPOLYLINE`, closed, mm)
/// - Layer `7`: Grainline (`LINE`, mm)
/// - Layer `8`: Internal lines / fold lines / darts (`LWPOLYLINE`, open, mm)
/// - Layer `11`: Interior cutouts / holes (`LWPOLYLINE`, closed, mm)
/// - Layer `19`: Pattern ID annotation (`TEXT`, mm)
pub fn export_panels_to_aama_dxf(panels: &[PanelSpecV2]) -> String {
    let mut out = String::with_capacity(panels.len() * 1024 + 512);
    let _ = writeln!(out, "0\nSECTION\n2\nHEADER");
    let _ = writeln!(out, "9\n$INSUNITS\n70\n4"); // 4 = millimeters (ASTM D6673)
    let _ = writeln!(out, "0\nENDSEC");
    let _ = writeln!(out, "0\nSECTION\n2\nENTITIES");

    // Lay out panels horizontally without overlap in DXF space (mm)
    let mut cursor_x_mm = 0.0_f32;
    for panel in panels {
        if panel.outer_loop.len() < 3 {
            continue;
        }
        let min_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let max_x = panel.outer_loop.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let max_y = panel.outer_loop.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        let shift_x = cursor_x_mm - min_x * 1000.0;
        let shift_y = -min_y * 1000.0;
        let to_mm = |p: [f32; 2]| -> (f32, f32) { (p[0] * 1000.0 + shift_x, p[1] * 1000.0 + shift_y) };

        // Layer 1: Outer cut boundary
        let _ = writeln!(out, "0\nLWPOLYLINE\n8\n1\n90\n{}\n70\n1", panel.outer_loop.len());
        for &p in &panel.outer_loop {
            let (x, y) = to_mm(p);
            let _ = writeln!(out, "10\n{x:.4}\n20\n{y:.4}");
        }

        // Layer 11: Cutout holes
        for hole in &panel.holes {
            if hole.len() < 3 {
                continue;
            }
            let _ = writeln!(out, "0\nLWPOLYLINE\n8\n11\n90\n{}\n70\n1", hole.len());
            for &p in hole {
                let (x, y) = to_mm(p);
                let _ = writeln!(out, "10\n{x:.4}\n20\n{y:.4}");
            }
        }

        // Layer 8: Internal lines / darts / pleats
        for il in &panel.internal_lines {
            if il.points_2d.len() < 2 {
                continue;
            }
            let _ = writeln!(out, "0\nLWPOLYLINE\n8\n8\n90\n{}\n70\n0", il.points_2d.len());
            for &p in &il.points_2d {
                let (x, y) = to_mm(p);
                let _ = writeln!(out, "10\n{x:.4}\n20\n{y:.4}");
            }
        }

        // Layer 7: Grainline (100 mm arrow centered in panel oriented along grain_deg)
        let cx = 0.5 * (min_x + max_x) * 1000.0 + shift_x;
        let cy = 0.5 * (min_y + max_y) * 1000.0 + shift_y;
        let g = (panel.grain_deg + 90.0).to_radians();
        let half_g = 50.0_f32;
        let (x0, y0) = (cx - half_g * g.cos(), cy - half_g * g.sin());
        let (x1, y1) = (cx + half_g * g.cos(), cy + half_g * g.sin());
        let _ = writeln!(
            out,
            "0\nLINE\n8\n7\n10\n{x0:.4}\n20\n{y0:.4}\n11\n{x1:.4}\n21\n{y1:.4}"
        );

        // Layer 19: Pattern Name annotation
        let _ = writeln!(
            out,
            "0\nTEXT\n8\n19\n10\n{cx:.4}\n20\n{cy:.4}\n40\n12.0\n1\nPiece Name: {}",
            panel.id
        );

        cursor_x_mm += (max_x - min_x) * 1000.0 + 80.0;
    }

    let _ = writeln!(out, "0\nENDSEC\n0\nEOF");
    out
}

/// Import panels from an AAMA / ASTM D6673 ASCII `.dxf` string back into `Vec<PanelSpecV2>`.
pub fn import_panels_from_aama_dxf(
    dxf_text: &str,
    default_fabric: &str,
    pd_mm: f32,
) -> Result<Vec<PanelSpecV2>, PatternError> {
    let lines: Vec<&str> = dxf_text.lines().map(str::trim).collect();
    if lines.len() < 4 {
        return Err(PatternError::CadParse("DXF content too short".into()));
    }

    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut idx = 0usize;
    while idx + 1 < lines.len() {
        if let Ok(code) = lines[idx].parse::<i32>() {
            pairs.push((code, lines[idx + 1]));
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let mut unit_scale_m = 0.001_f32; // default mm -> m (ASTM D6673)
    for w in pairs.windows(2) {
        if w[0].0 == 9 && w[0].1 == "$INSUNITS" && w[1].0 == 70 {
            unit_scale_m = match w[1].1 {
                "1" => 0.0254, // inches
                "4" => 0.001,  // mm
                "5" => 0.01,   // cm
                "6" => 1.0,    // m
                _ => 0.001,
            };
        }
    }

    let mut cut_loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut hole_loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut internal_polylines: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut grain_lines: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut text_labels: Vec<([f32; 2], String)> = Vec::new();

    let mut i = 0usize;
    while i < pairs.len() {
        if pairs[i].0 == 0 && pairs[i].1 == "LWPOLYLINE" {
            let mut layer = "1";
            let mut pts: Vec<[f32; 2]> = Vec::new();
            let mut cur_x: Option<f32> = None;
            i += 1;
            while i < pairs.len() && pairs[i].0 != 0 {
                match pairs[i].0 {
                    8 => layer = pairs[i].1,
                    10 => cur_x = pairs[i].1.parse::<f32>().ok(),
                    20 => {
                        if let (Some(x), Ok(y)) = (cur_x.take(), pairs[i].1.parse::<f32>()) {
                            pts.push([x * unit_scale_m, y * unit_scale_m]);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            if pts.len() >= 2 {
                match layer {
                    "1" | "CUT" => {
                        let cl = clean_loop_ccw(&pts);
                        if cl.len() >= 3 {
                            cut_loops.push(cl);
                        }
                    }
                    "11" | "INTCUT" => {
                        let mut hl = clean_loop_ccw(&pts);
                        hl.reverse(); // CW hole
                        if hl.len() >= 3 {
                            hole_loops.push(hl);
                        }
                    }
                    "8" | "INT" | "4" => internal_polylines.push(pts),
                    _ => {}
                }
            }
        } else if pairs[i].0 == 0 && pairs[i].1 == "POLYLINE" {
            let mut layer = "1";
            let mut pts: Vec<[f32; 2]> = Vec::new();
            i += 1;
            while i < pairs.len() {
                if pairs[i].0 == 0 && pairs[i].1 == "SEQEND" {
                    i += 1;
                    break;
                }
                if pairs[i].0 == 8 {
                    layer = pairs[i].1;
                }
                if pairs[i].0 == 0 && pairs[i].1 == "VERTEX" {
                    let mut vx = 0.0_f32;
                    let mut vy = 0.0_f32;
                    let mut got_x = false;
                    let mut got_y = false;
                    i += 1;
                    while i < pairs.len() && pairs[i].0 != 0 {
                        if pairs[i].0 == 10 {
                            if let Ok(x) = pairs[i].1.parse::<f32>() {
                                vx = x * unit_scale_m;
                                got_x = true;
                            }
                        } else if pairs[i].0 == 20
                            && let Ok(y) = pairs[i].1.parse::<f32>()
                        {
                            vy = y * unit_scale_m;
                            got_y = true;
                        }
                        i += 1;
                    }
                    if got_x && got_y {
                        pts.push([vx, vy]);
                    }
                    continue;
                }
                i += 1;
            }
            if pts.len() >= 3 && (layer == "1" || layer == "CUT") {
                cut_loops.push(clean_loop_ccw(&pts));
            } else if pts.len() >= 3 && (layer == "11" || layer == "INTCUT") {
                let mut hl = clean_loop_ccw(&pts);
                hl.reverse();
                hole_loops.push(hl);
            } else if pts.len() >= 2 && (layer == "8" || layer == "INT") {
                internal_polylines.push(pts);
            }
        } else if pairs[i].0 == 0 && pairs[i].1 == "LINE" {
            let mut layer = "";
            let (mut x0, mut y0, mut x1, mut y1) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            i += 1;
            while i < pairs.len() && pairs[i].0 != 0 {
                match pairs[i].0 {
                    8 => layer = pairs[i].1,
                    10 => x0 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    20 => y0 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    11 => x1 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    21 => y1 = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    _ => {}
                }
                i += 1;
            }
            if layer == "7" || layer == "GRAIN" {
                grain_lines.push(([x0, y0], [x1, y1]));
            }
        } else if pairs[i].0 == 0 && pairs[i].1 == "TEXT" {
            let (mut x, mut y) = (0.0_f32, 0.0_f32);
            let mut txt = String::new();
            i += 1;
            while i < pairs.len() && pairs[i].0 != 0 {
                match pairs[i].0 {
                    10 => x = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    20 => y = pairs[i].1.parse().unwrap_or(0.0) * unit_scale_m,
                    1 => txt = pairs[i].1.to_string(),
                    _ => {}
                }
                i += 1;
            }
            if !txt.is_empty() {
                text_labels.push(([x, y], txt));
            }
        } else {
            i += 1;
        }
    }

    if cut_loops.is_empty() {
        return Err(PatternError::CadParse(
            "no closed layer-1 cut boundary polylines found in DXF".into(),
        ));
    }

    let mut panels = Vec::with_capacity(cut_loops.len());
    for (p_idx, outer) in cut_loops.into_iter().enumerate() {
        // Assign matching text label inside outer polygon
        let mut id = format!("dxf_panel_{p_idx}");
        for (pt, txt) in &text_labels {
            if point_in_poly_2d(*pt, &outer) {
                let cleaned = txt
                    .strip_prefix("Piece Name:")
                    .unwrap_or(txt)
                    .trim()
                    .replace(' ', "_");
                if !cleaned.is_empty() {
                    id = cleaned;
                    break;
                }
            }
        }

        // Assign grainline angle
        let mut grain_deg = 0.0_f32;
        for &(g0, g1) in &grain_lines {
            let mid = [0.5 * (g0[0] + g1[0]), 0.5 * (g0[1] + g1[1])];
            if point_in_poly_2d(mid, &outer) {
                let ang = (g1[1] - g0[1]).atan2(g1[0] - g0[0]).to_degrees() - 90.0;
                grain_deg = ((ang + 180.0).rem_euclid(360.0)) - 180.0;
                break;
            }
        }

        // Assign interior holes & internal lines
        let holes: Vec<Vec<[f32; 2]>> = hole_loops
            .iter()
            .filter(|h| !h.is_empty() && point_in_poly_2d(h[0], &outer))
            .cloned()
            .collect();
        let internal_lines: Vec<InternalLine> = internal_polylines
            .iter()
            .enumerate()
            .filter(|(_, il)| !il.is_empty() && point_in_poly_2d(il[0], &outer))
            .map(|(li, il)| InternalLine {
                id: format!("dxf_internal_{li}"),
                points_2d: il.clone(),
                fold_angle_deg: None,
                fold_strength: 0.0,
            })
            .collect();

        // Normalize panel local UV origin to (0, 0)
        let min_x = outer.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        let min_y = outer.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let shift = |p: [f32; 2]| -> [f32; 2] { [p[0] - min_x, p[1] - min_y] };
        let outer_norm: Vec<[f32; 2]> = outer.into_iter().map(shift).collect();
        let holes_norm: Vec<Vec<[f32; 2]>> = holes
            .into_iter()
            .map(|h| h.into_iter().map(shift).collect())
            .collect();
        let lines_norm: Vec<InternalLine> = internal_lines
            .into_iter()
            .map(|mut il| {
                il.points_2d = il.points_2d.into_iter().map(shift).collect();
                il
            })
            .collect();

        let m = outer_norm.len();
        let named_edges = (0..m)
            .map(|k| NamedEdge {
                name: format!("edge_{k}"),
                vertex_indices: vec![k, (k + 1) % m],
            })
            .collect();

        panels.push(PanelSpecV2 {
            id,
            fabric: default_fabric.into(),
            layer: 0,
            grain_deg,
            particle_distance_mm: pd_mm,
            mesh_mode: MeshMode::Tri,
            outer_loop: outer_norm,
            named_edges,
            holes: holes_norm,
            internal_lines: lines_norm,
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
        });
    }

    Ok(panels)
}

/// Result of inverse OBJ UV 2D pattern & sewing seam extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjExtractResult {
    pub panels: Vec<PanelSpecV2>,
    pub seams: Vec<SeamSpecV2>,
    pub island_count: usize,
}

/// Parse a 3D `.obj` garment mesh (`v`, `vt`, `f v/vt ...`), partition into UV islands,
/// extract clean 2D `PanelSpecV2` boundaries per island, and automatically synthesize
/// `SeamSpecV2` sewing constraints where distinct UV islands share a 3D boundary edge.
pub fn extract_panels_from_obj_uv(
    obj_text: &str,
    uv_scale_m: f32,
    default_fabric: &str,
    pd_mm: f32,
) -> Result<ObjExtractResult, PatternError> {
    let mut verts_3d: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    // Each triangle stores [(v_idx, vt_idx); 3]
    let mut tris: Vec<[(usize, usize); 3]> = Vec::new();

    for raw_line in obj_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let z: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                verts_3d.push([x, y, z]);
            }
            Some("vt") => {
                let u: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                let v: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                uvs.push([u * uv_scale_m, v * uv_scale_m]);
            }
            Some("f") => {
                let mut face_idx: Vec<(usize, usize)> = Vec::new();
                for tok in parts {
                    let segs: Vec<&str> = tok.split('/').collect();
                    if segs.len() < 2 || segs[1].is_empty() {
                        return Err(PatternError::CadParse(
                            "OBJ face missing UV texture coordinate index (expected v/vt)".into(),
                        ));
                    }
                    let vi = segs[0]
                        .parse::<isize>()
                        .map_err(|_| PatternError::CadParse(format!("bad v index '{tok}'")))?;
                    let ti = segs[1]
                        .parse::<isize>()
                        .map_err(|_| PatternError::CadParse(format!("bad vt index '{tok}'")))?;
                    let v_u = if vi > 0 { (vi - 1) as usize } else { (verts_3d.len() as isize + vi) as usize };
                    let t_u = if ti > 0 { (ti - 1) as usize } else { (uvs.len() as isize + ti) as usize };
                    face_idx.push((v_u, t_u));
                }
                for k in 1..face_idx.len().saturating_sub(1) {
                    tris.push([face_idx[0], face_idx[k], face_idx[k + 1]]);
                }
            }
            _ => {}
        }
    }

    if tris.is_empty() || uvs.is_empty() {
        return Err(PatternError::CadParse(
            "OBJ contains no textured triangles".into(),
        ));
    }

    // Connected components of triangles in UV space (shared vt indices)
    let mut vt_to_tris: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        for &(_, vt) in tri {
            vt_to_tris.entry(vt).or_default().push(ti);
        }
    }

    let mut tri_island = vec![usize::MAX; tris.len()];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    for ti in 0..tris.len() {
        if tri_island[ti] != usize::MAX {
            continue;
        }
        let iid = islands.len();
        let mut stack = vec![ti];
        let mut members = Vec::new();
        tri_island[ti] = iid;
        while let Some(cur) = stack.pop() {
            members.push(cur);
            for &(_, vt) in &tris[cur] {
                if let Some(adj) = vt_to_tris.get(&vt) {
                    for &nt in adj {
                        if tri_island[nt] == usize::MAX {
                            tri_island[nt] = iid;
                            stack.push(nt);
                        }
                    }
                }
            }
        }
        islands.push(members);
    }

    let mut panels: Vec<PanelSpecV2> = Vec::with_capacity(islands.len());
    // Track 3D boundary edge -> list of (panel_id, edge_name) for automatic seam discovery
    let mut shared_3d_edges: HashMap<(usize, usize), Vec<(String, String)>> = HashMap::new();

    for (iid, tri_ids) in islands.iter().enumerate() {
        let mut dir_uv_edges: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        for &ti in tri_ids {
            let t = tris[ti];
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                dir_uv_edges.insert((a.1, b.1), (a.0, b.0));
            }
        }
        let mut next_uv: HashMap<usize, usize> = HashMap::new();
        let mut edge_3d_map: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
        for (&(ta, tb), &(va, vb)) in &dir_uv_edges {
            if !dir_uv_edges.contains_key(&(tb, ta)) {
                next_uv.insert(ta, tb);
                edge_3d_map.insert((ta, tb), (va, vb));
            }
        }
        // Trace boundary cycle
        let mut visited: HashSet<usize> = HashSet::new();
        let mut best_cycle: Vec<usize> = Vec::new();
        let starts: Vec<usize> = next_uv.keys().copied().collect();
        for s in starts {
            if visited.contains(&s) {
                continue;
            }
            let mut cyc = Vec::new();
            let mut cur = s;
            while visited.insert(cur) {
                cyc.push(cur);
                if let Some(&nx) = next_uv.get(&cur) {
                    cur = nx;
                    if cur == s {
                        break;
                    }
                } else {
                    break;
                }
            }
            if cyc.len() > best_cycle.len() {
                best_cycle = cyc;
            }
        }
        if best_cycle.len() < 3 {
            continue;
        }
        let mut loop_pts: Vec<[f32; 2]> = best_cycle.iter().map(|&vt| uvs[vt]).collect();
        let reversed = signed_area_2d(&loop_pts) < 0.0;
        if reversed {
            loop_pts.reverse();
            best_cycle.reverse();
        }
        let pid = format!("obj_panel_{iid}");
        let m = loop_pts.len();
        let mut named_edges = Vec::with_capacity(m);
        for k in 0..m {
            let kn = (k + 1) % m;
            let ename = format!("edge_{k}");
            named_edges.push(NamedEdge {
                name: ename.clone(),
                vertex_indices: vec![k, kn],
            });
            let (ta, tb) = (best_cycle[k], best_cycle[kn]);
            let vpair = edge_3d_map
                .get(&(ta, tb))
                .or_else(|| edge_3d_map.get(&(tb, ta)));
            if let Some(&(va, vb)) = vpair {
                let key = if va < vb { (va, vb) } else { (vb, va) };
                shared_3d_edges.entry(key).or_default().push((pid.clone(), ename));
            }
        }

        panels.push(PanelSpecV2 {
            id: pid,
            fabric: default_fabric.into(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: pd_mm,
            mesh_mode: MeshMode::Tri,
            outer_loop: loop_pts,
            named_edges,
            holes: vec![],
            internal_lines: vec![],
            zones: vec![],
            local_refinements: vec![],
            arrange: None,
        });
    }

    // Group shared 3D boundary edges between pairs of panels into M:N SeamSpecV2 entries
    let mut pair_edges: HashMap<(String, String), (Vec<EdgeRef>, Vec<EdgeRef>)> = HashMap::new();
    for entries in shared_3d_edges.values() {
        if entries.len() == 2 && entries[0].0 != entries[1].0 {
            let (p0, e0) = &entries[0];
            let (p1, e1) = &entries[1];
            let key = if p0 < p1 {
                (p0.clone(), p1.clone())
            } else {
                (p1.clone(), p0.clone())
            };
            let entry = pair_edges.entry(key).or_default();
            if p0 < p1 {
                entry.0.push(EdgeRef { panel: p0.clone(), edge: e0.clone(), t0: 0.0, t1: 1.0 });
                entry.1.push(EdgeRef { panel: p1.clone(), edge: e1.clone(), t0: 0.0, t1: 1.0 });
            } else {
                entry.0.push(EdgeRef { panel: p1.clone(), edge: e1.clone(), t0: 0.0, t1: 1.0 });
                entry.1.push(EdgeRef { panel: p0.clone(), edge: e0.clone(), t0: 0.0, t1: 1.0 });
            }
        }
    }

    let mut seams = Vec::new();
    for (idx, ((pa, pb), (em, en))) in pair_edges.into_iter().enumerate() {
        seams.push(SeamSpecV2 {
            id: format!("obj_seam_{idx}_{pa}_{pb}"),
            side_m: em,
            side_n: en,
            reverse: ReverseMode::Auto,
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
        });
    }

    Ok(ObjExtractResult {
        island_count: panels.len(),
        panels,
        seams,
    })
}
