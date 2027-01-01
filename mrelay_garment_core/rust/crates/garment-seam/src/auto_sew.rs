//! v0.4.0 Marvelous Designer Auto-Sewing, Check Sewing Length Audit, and MD Core Trim Compilation.
//!
//! Provides:
//! - `auto_infer_seams`: semantic + metric + 3D-arrangement-aware greedy max-weight bipartite seam matcher.
//! - `check_sewing_lengths`: audits seam side arc lengths (flagging `|len_a - len_b| > threshold_mm`,
//!   MD's default 1-inch `25.4 mm` warning) and directional notch count/alignment parity.
//! - `compile_md_core_trims`: compiles `ZipperSpec`, `PuckeringSpec`, and `SeamTapeSpec` into
//!   solver-ready `CompiledSeams` constraints.

use crate::{CompiledSeams, GarmentPanelOffsets, SeamError, extract_chain_with_arclen, nearest_vertex_at_u};
use garment_ir::{
    ArrangeSpecV2, AutoSeamReport, BendConstraintPod, EdgeRef, EdgeTargetKind, PanelSpecV2,
    PuckeringSpec, ReverseMode, SeamConstraintPod, SeamLengthAlert, SeamLineType, SeamSpecV2,
    SeamTapeSpec, SeamType, SublayerOrder, ZipperSpec,
};
use std::collections::{HashMap, HashSet};

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn polyline_length_2d(pts: &[[f32; 2]]) -> f32 {
    if pts.len() < 2 {
        return 0.0;
    }
    pts.windows(2).map(|w| dist2(w[0], w[1])).sum()
}

/// Extract the 2D polyline points for an `EdgeRef` on a `PanelSpecV2`, clipped to `[t0, t1]`.
fn edge_ref_polyline_and_len_m(panel: &PanelSpecV2, er: &EdgeRef) -> Option<(Vec<[f32; 2]>, f32)> {
    let full_pts: Vec<[f32; 2]> = match er.target {
        EdgeTargetKind::InternalLine => panel
            .internal_lines
            .iter()
            .find(|l| l.id == er.edge)
            .map(|l| l.points_2d.clone())?,
        EdgeTargetKind::BoundaryEdge => {
            if let Some(ne) = panel.named_edges.iter().find(|e| e.name == er.edge) {
                ne.vertex_indices
                    .iter()
                    .filter_map(|&vi| panel.outer_loop.get(vi).copied())
                    .collect()
            } else {
                panel
                    .internal_lines
                    .iter()
                    .find(|l| l.id == er.edge)
                    .map(|l| l.points_2d.clone())?
            }
        }
    };
    if full_pts.len() < 2 {
        return None;
    }
    let full_len = polyline_length_2d(&full_pts);
    let span = (er.t1 - er.t0).clamp(0.0, 1.0);
    Some((full_pts, full_len * span))
}

#[derive(Debug, Clone)]
struct CandidateEdge {
    panel_idx: usize,
    panel_id: String,
    edge_name: String,
    len_m: f32,
    tangent_2d: [f32; 2],
    arrange_pos: Option<[f32; 3]>,
}

fn estimate_panel_arrange_center(panel: &PanelSpecV2) -> Option<[f32; 3]> {
    match panel.arrange.as_ref()? {
        ArrangeSpecV2::BvWrap {
            group,
            h_norm,
            theta_deg,
            offset_mm,
            ..
        } => {
            let r = 0.16 + *offset_mm * 0.001;
            let rad = theta_deg.to_radians();
            let group_y = match group {
                garment_ir::BvGroup::Neck => 1.45,
                garment_ir::BvGroup::Torso => 1.15,
                garment_ir::BvGroup::Pelvis => 0.88,
                garment_ir::BvGroup::ArmL | garment_ir::BvGroup::ArmR => 1.25,
                garment_ir::BvGroup::LegL | garment_ir::BvGroup::LegR => 0.45,
            };
            let group_x = match group {
                garment_ir::BvGroup::ArmL => -0.25,
                garment_ir::BvGroup::ArmR => 0.25,
                garment_ir::BvGroup::LegL => -0.10,
                garment_ir::BvGroup::LegR => 0.10,
                _ => 0.0,
            };
            Some([
                group_x + r * rad.sin(),
                group_y + (*h_norm - 0.5) * 0.35,
                r * rad.cos(),
            ])
        }
        ArrangeSpecV2::Manual { translation, .. } => Some(*translation),
        ArrangeSpecV2::Superimpose { .. } | ArrangeSpecV2::LayerClone { .. } => None,
    }
}

/// Normalize edge name by stripping side qualifiers (`_l`, `_r`, `_left`, `_right`, `left_`, `right_`,
/// `front_`, `back_`) while preserving whether it is explicitly left (`Some(false)`) or right (`Some(true)`).
fn parse_edge_semantics(edge_name: &str, panel_id: &str) -> (String, Option<bool>) {
    let low = edge_name.trim().to_ascii_lowercase();
    let p_low = panel_id.trim().to_ascii_lowercase();

    let side = if low.ends_with("_left")
        || low.ends_with("_l")
        || low.starts_with("left_")
        || low == "left"
    {
        Some(false)
    } else if low.ends_with("_right")
        || low.ends_with("_r")
        || low.starts_with("right_")
        || low == "right"
    {
        Some(true)
    } else if p_low.contains("_left") || p_low.ends_with("_l") || p_low.starts_with("left_") {
        Some(false)
    } else if p_low.contains("_right") || p_low.ends_with("_r") || p_low.starts_with("right_") {
        Some(true)
    } else {
        None
    };

    let mut base = low.clone();
    for pat in [
        "_left", "_right", "left_", "right_", "_front", "_back", "front_", "back_",
    ] {
        base = base.replace(pat, "");
    }
    if (base.ends_with("_l") || base.ends_with("_r")) && base.len() > 2 {
        base.truncate(base.len() - 2);
    }
    base = base.trim_matches('_').to_string();
    (base, side)
}

/// Compute semantic compatibility score in `[0.0, 1.0]` between two boundary edges on distinct panels.
fn semantic_edge_score(a: &CandidateEdge, b: &CandidateEdge) -> f32 {
    let (base_a, side_a) = parse_edge_semantics(&a.edge_name, &a.panel_id);
    let (base_b, side_b) = parse_edge_semantics(&b.edge_name, &b.panel_id);

    // Explicit tailoring seam pairs (Marvelous Designer / industrial patternmaking conventions)
    let is_pair = |x: &str, y: &str| -> bool {
        (base_a == x && base_b == y) || (base_a == y && base_b == x)
    };
    let contains_pair = |x: &str, y: &str| -> bool {
        (base_a.contains(x) && base_b.contains(y)) || (base_a.contains(y) && base_b.contains(x))
    };

    // High-confidence named tailoring matches
    let mut score: f32 = if is_pair("side_seam", "side_seam")
        || is_pair("side", "side")
        || is_pair("shoulder", "shoulder")
        || is_pair("inseam", "inseam")
        || is_pair("outseam", "outseam")
        || is_pair("crotch", "crotch")
        || is_pair("waist", "waist")
        || is_pair("center_back", "center_back")
        || is_pair("center_front", "center_front")
        || is_pair("underarm", "underarm")
        || is_pair("cuff", "cuff")
        || is_pair("princess", "princess")
        || is_pair("yoke", "yoke")
    {
        1.0
    } else if is_pair("armhole", "sleeve_cap")
        || contains_pair("armhole", "sleeve_cap")
        || contains_pair("armscye", "sleeve_cap")
        || is_pair("neckline", "neck_attach")
        || contains_pair("neck", "collar")
        || contains_pair("waist", "waistband")
        || contains_pair("cuff", "sleeve_hem")
    {
        0.95
    } else if (a.edge_name == "left" && b.edge_name == "right")
        || (a.edge_name == "right" && b.edge_name == "left")
    {
        // Generic 4-sided edges from healed/rectangular panels: side-to-side join
        0.65
    } else if base_a == base_b
        && !base_a.is_empty()
        && !matches!(base_a.as_str(), "hem" | "bottom" | "top" | "edge_0" | "edge_1" | "edge_2" | "edge_3")
    {
        0.85
    } else {
        0.0
    };

    if score <= 0.0 {
        return 0.0;
    }

    // Penalize cross-body mismatch (e.g. left shoulder <-> right shoulder on front vs back panels)
    // unless joining center_front / center_back / crotch / generic left<->right
    let is_center_join = base_a.contains("center")
        || base_a.contains("crotch")
        || (a.edge_name == "left" && b.edge_name == "right")
        || (a.edge_name == "right" && b.edge_name == "left");
    if !is_center_join
        && let (Some(sa), Some(sb)) = (side_a, side_b)
    {
        if sa != sb {
            // Opposite left/right anatomical sides should not cross-sew across the torso
            score *= 0.15;
        } else {
            score = (score + 0.05).min(1.0);
        }
    }

    // Boost front<->back pairing for side/shoulder/inseam/outseam
    let pa = a.panel_id.to_ascii_lowercase();
    let pb = b.panel_id.to_ascii_lowercase();
    let front_back = (pa.contains("front") && pb.contains("back"))
        || (pa.contains("back") && pb.contains("front"));
    if front_back && (base_a.contains("side") || base_a.contains("shoulder") || base_a.contains("seam")) {
        score = (score + 0.08).min(1.0);
    }

    score
}

/// Infer sewing seams automatically across `panels` using semantic edge compatibility,
/// relative arc-length similarity (`|La - Lb| / max(La, Lb) <= length_tol_pct`), and
/// 3D arrangement proximity via greedy maximum-weight bipartite matching.
///
/// Note: `length_tol_pct` accepts either a fraction in `(0.0, 1.0]` (e.g. `0.15` = 15%)
/// or a percentage in `(1.0, 100.0]` (e.g. `15.0` = 15%).
pub fn auto_infer_seams(panels: &[PanelSpecV2], length_tol_pct: f32) -> AutoSeamReport {
    let tol_frac = if !length_tol_pct.is_finite() || length_tol_pct <= 0.0 {
        0.15
    } else if length_tol_pct > 1.0 {
        (length_tol_pct * 0.01).clamp(0.01, 1.0)
    } else {
        length_tol_pct.clamp(0.01, 1.0)
    };

    let mut edges: Vec<CandidateEdge> = Vec::new();
    for (p_idx, panel) in panels.iter().enumerate() {
        let arrange_pos = estimate_panel_arrange_center(panel);
        for ne in &panel.named_edges {
            let pts: Vec<[f32; 2]> = ne
                .vertex_indices
                .iter()
                .filter_map(|&vi| panel.outer_loop.get(vi).copied())
                .collect();
            if pts.len() < 2 {
                continue;
            }
            let len_m = polyline_length_2d(&pts);
            if len_m < 1e-4 {
                continue;
            }
            let dx = pts.last().unwrap()[0] - pts[0][0];
            let dy = pts.last().unwrap()[1] - pts[0][1];
            let dl = dx.hypot(dy).max(1e-8);
            edges.push(CandidateEdge {
                panel_idx: p_idx,
                panel_id: panel.id.clone(),
                edge_name: ne.name.clone(),
                len_m,
                tangent_2d: [dx / dl, dy / dl],
                arrange_pos,
            });
        }
    }

    // Score all cross-panel candidate edge pairs
    #[derive(Debug, Clone)]
    struct ScoredPair {
        i: usize,
        j: usize,
        score: f32,
    }
    let mut candidates: Vec<ScoredPair> = Vec::new();

    for i in 0..edges.len() {
        for j in (i + 1)..edges.len() {
            let ea = &edges[i];
            let eb = &edges[j];
            if ea.panel_idx == eb.panel_idx {
                continue;
            }

            let sem = semantic_edge_score(ea, eb);
            if sem <= 0.2 {
                continue;
            }

            let max_len = ea.len_m.max(eb.len_m).max(1e-6);
            let rel_diff = (ea.len_m - eb.len_m).abs() / max_len;
            if rel_diff > tol_frac {
                continue;
            }
            let len_sim = (1.0 - rel_diff / tol_frac.max(1e-4)).clamp(0.0, 1.0);

            // Optional 3D arrangement proximity bonus
            let prox_bonus = match (ea.arrange_pos, eb.arrange_pos) {
                (Some(pa), Some(pb)) => {
                    let d = dist3(pa, pb);
                    0.15 * (-d / 0.6).exp()
                }
                _ => 0.0,
            };

            let total_score = 0.65 * sem + 0.35 * len_sim + prox_bonus;
            candidates.push(ScoredPair {
                i,
                j,
                score: total_score,
            });
        }
    }

    // Deterministic descending score sort for greedy maximum-weight bipartite matching
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| edges[a.i].panel_id.cmp(&edges[b.i].panel_id))
            .then_with(|| edges[a.i].edge_name.cmp(&edges[b.i].edge_name))
            .then_with(|| edges[a.j].panel_id.cmp(&edges[b.j].panel_id))
            .then_with(|| edges[a.j].edge_name.cmp(&edges[b.j].edge_name))
    });

    let mut used_edges: HashSet<usize> = HashSet::new();
    let mut inferred_seams: Vec<SeamSpecV2> = Vec::new();

    for cand in candidates {
        if used_edges.contains(&cand.i) || used_edges.contains(&cand.j) {
            continue;
        }
        used_edges.insert(cand.i);
        used_edges.insert(cand.j);

        let ea = &edges[cand.i];
        let eb = &edges[cand.j];

        // Determine reverse mode from 2D edge tangent alignment:
        // On two CCW panels stitched face-to-face (e.g., front right edge going up +Y and back
        // left edge going down -Y, or side_seam going +Y vs -Y), opposite tangents (dot < 0)
        // must be Reversed so bottom stitches to bottom and top stitches to top without twisting!
        let dot = ea.tangent_2d[0] * eb.tangent_2d[0] + ea.tangent_2d[1] * eb.tangent_2d[1];
        let reverse = if dot < 0.0 {
            ReverseMode::Reversed
        } else {
            ReverseMode::Forward
        };

        let seam_id = format!(
            "auto_{}_{}_to_{}_{}",
            ea.panel_id, ea.edge_name, eb.panel_id, eb.edge_name
        );

        inferred_seams.push(SeamSpecV2 {
            id: seam_id,
            side_m: vec![EdgeRef::boundary(&ea.panel_id, &ea.edge_name, 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary(&eb.panel_id, &eb.edge_name, 0.0, 1.0)],
            reverse,
            seam_type: SeamType::Flat,
            seam_line_type: SeamLineType::Custom,
            sublayer: SublayerOrder::Auto,
            weld: true,
            add_bend_across_weld: true,
            ..Default::default()
        });
    }

    let length_mismatch_alerts = check_sewing_lengths(panels, &inferred_seams, 25.4);
    AutoSeamReport {
        inferred_seams,
        length_mismatch_alerts,
    }
}

/// Audit sewing line arc lengths and directional notch parity across all `seams`.
/// Flags any seam whose side length difference `|len_a_mm - len_b_mm| > threshold_mm`
/// (Marvelous Designer's standard 1-inch = `25.4 mm` threshold) or whose notch counts /
/// directional positions fail to match between `side_m` and `side_n`.
pub fn check_sewing_lengths(
    panels: &[PanelSpecV2],
    seams: &[SeamSpecV2],
    threshold_mm: f32,
) -> Vec<SeamLengthAlert> {
    let thresh = if threshold_mm.is_finite() && threshold_mm >= 0.0 {
        threshold_mm
    } else {
        25.4
    };
    let panel_map: HashMap<&str, &PanelSpecV2> =
        panels.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut alerts = Vec::new();

    for seam in seams {
        let mut len_m_m = 0.0_f32;
        let mut len_n_m = 0.0_f32;
        let mut notches_m: Vec<(f32, u8)> = Vec::new();
        let mut notches_n: Vec<(f32, u8)> = Vec::new();

        // Accumulate M-side length & notches
        let mut side_m_lens = Vec::with_capacity(seam.side_m.len());
        for er in &seam.side_m {
            let l = panel_map
                .get(er.panel.as_str())
                .and_then(|p| edge_ref_polyline_and_len_m(p, er))
                .map(|(_, len)| len)
                .unwrap_or(0.0);
            side_m_lens.push(l);
            len_m_m += l;
        }
        let mut acc_m = 0.0_f32;
        for (er, &seg_l) in seam.side_m.iter().zip(&side_m_lens) {
            if let Some(panel) = panel_map.get(er.panel.as_str()) {
                let span = (er.t1 - er.t0).max(1e-6);
                for notch in &panel.notches {
                    if notch.edge == er.edge && notch.u >= er.t0 - 1e-4 && notch.u <= er.t1 + 1e-4 {
                        let local_frac = ((notch.u - er.t0) / span).clamp(0.0, 1.0);
                        let u_global = if len_m_m > 1e-6 {
                            (acc_m + local_frac * seg_l) / len_m_m
                        } else {
                            local_frac
                        };
                        notches_m.push((u_global, notch.count.max(1)));
                    }
                }
            }
            acc_m += seg_l;
        }

        // Accumulate N-side length & notches
        let mut side_n_lens = Vec::with_capacity(seam.side_n.len());
        for er in &seam.side_n {
            let l = panel_map
                .get(er.panel.as_str())
                .and_then(|p| edge_ref_polyline_and_len_m(p, er))
                .map(|(_, len)| len)
                .unwrap_or(0.0);
            side_n_lens.push(l);
            len_n_m += l;
        }
        let mut acc_n = 0.0_f32;
        for (er, &seg_l) in seam.side_n.iter().zip(&side_n_lens) {
            if let Some(panel) = panel_map.get(er.panel.as_str()) {
                let span = (er.t1 - er.t0).max(1e-6);
                for notch in &panel.notches {
                    if notch.edge == er.edge && notch.u >= er.t0 - 1e-4 && notch.u <= er.t1 + 1e-4 {
                        let local_frac = ((notch.u - er.t0) / span).clamp(0.0, 1.0);
                        let u_global = if len_n_m > 1e-6 {
                            (acc_n + local_frac * seg_l) / len_n_m
                        } else {
                            local_frac
                        };
                        notches_n.push((u_global, notch.count.max(1)));
                    }
                }
            }
            acc_n += seg_l;
        }

        // Check directional notch parity (total count + position alignment respecting reverse)
        let total_notches_m: u32 = notches_m.iter().map(|&(_, c)| u32::from(c)).sum();
        let total_notches_n: u32 = notches_n.iter().map(|&(_, c)| u32::from(c)).sum();
        let mut notch_mismatch = total_notches_m != total_notches_n;
        if !notch_mismatch && !notches_m.is_empty() && notches_m.len() == notches_n.len() {
            let mut um: Vec<(f32, u8)> = notches_m;
            let mut un: Vec<(f32, u8)> = notches_n
                .into_iter()
                .map(|(u, c)| {
                    let mapped_u = if matches!(seam.reverse, ReverseMode::Reversed) {
                        1.0 - u
                    } else {
                        u
                    };
                    (mapped_u, c)
                })
                .collect();
            um.sort_by(|a, b| a.0.total_cmp(&b.0));
            un.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (a, b) in um.iter().zip(&un) {
                if a.1 != b.1 || (a.0 - b.0).abs() > 0.12 {
                    notch_mismatch = true;
                    break;
                }
            }
        }

        let len_a_mm = len_m_m * 1000.0;
        let len_b_mm = len_n_m * 1000.0;
        let diff_mm = (len_a_mm - len_b_mm).abs();
        let ratio = if len_b_mm > 1e-4 {
            len_a_mm / len_b_mm
        } else {
            1.0
        };

        if diff_mm > thresh || notch_mismatch {
            let mut reasons = Vec::new();
            if diff_mm > thresh {
                reasons.push(format!(
                    "length mismatch {:.2} mm > {:.1} mm (side_m={:.2} mm vs side_n={:.2} mm, ratio={:.3})",
                    diff_mm, thresh, len_a_mm, len_b_mm, ratio
                ));
            }
            if notch_mismatch {
                reasons.push(format!(
                    "directional notch parity mismatch (side_m={} vs side_n={})",
                    total_notches_m, total_notches_n
                ));
            }
            alerts.push(SeamLengthAlert {
                seam_id: seam.id.clone(),
                len_a_mm,
                len_b_mm,
                diff_mm,
                ratio,
                threshold_mm: thresh,
                notch_mismatch,
                message: reasons.join("; "),
            });
        }
    }

    alerts
}

// ============================================================================
// MD Core Trim Compilation (`ZipperSpec`, `PuckeringSpec`, `SeamTapeSpec`)
// ============================================================================

/// Compile v0.4.0 Marvelous Designer `ZipperSpec`, `PuckeringSpec`, and `SeamTapeSpec`
/// into solver-ready constraints appended onto `out`.
pub fn compile_md_core_trims(
    offsets: &GarmentPanelOffsets,
    panels: Option<&HashMap<String, PanelSpecV2>>,
    seams: &[SeamSpecV2],
    zippers: &[ZipperSpec],
    puckerings: &[PuckeringSpec],
    seam_tapes: &[SeamTapeSpec],
    out: &mut CompiledSeams,
) -> Result<(), SeamError> {
    let is_panel_sewing_disabled = |panel_id: &str| -> bool {
        panels
            .and_then(|pm| pm.get(panel_id))
            .is_some_and(|p| p.deactivated && p.deactivate_sewing)
    };

    // 1. Zippers: stitch `t >= open_ratio` as hard-closed seam constraints while leaving
    //    `t < open_ratio` free (open V-slit), and stiffen tape along both edges.
    for zip in zippers {
        zip.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;
        if is_panel_sewing_disabled(&zip.panel_a) || is_panel_sewing_disabled(&zip.panel_b) {
            continue;
        }
        let er_a = EdgeRef::boundary(&zip.panel_a, &zip.edge_a, 0.0, 1.0);
        let er_b = EdgeRef::boundary(&zip.panel_b, &zip.edge_b, 0.0, 1.0);
        let chain_a = extract_chain_with_arclen(&zip.id, &[er_a], offsets, panels)?;
        let mut chain_b = extract_chain_with_arclen(&zip.id, &[er_b], offsets, panels)?;

        // Auto-align endpoints to prevent twisted seams, with explicit `zip.reverse` override flip
        let d_fwd = dist3(chain_a[0].2, chain_b[0].2)
            + dist3(chain_a.last().unwrap().2, chain_b.last().unwrap().2);
        let d_rev = dist3(chain_a[0].2, chain_b.last().unwrap().2)
            + dist3(chain_a.last().unwrap().2, chain_b[0].2);
        let do_rev = (d_rev < d_fwd) ^ zip.reverse;
        if do_rev {
            chain_b.reverse();
            for entry in &mut chain_b {
                entry.1 = 1.0 - entry.1;
            }
        }

        // Closed teeth region: t >= open_ratio
        let teeth_comp = 1e-7_f32;
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        for &(va, ua, _) in &chain_a {
            if ua + 1e-4 >= zip.open_ratio {
                let vb = nearest_vertex_at_u(&chain_b, ua);
                if va != vb {
                    let key = if va < vb { (va, vb) } else { (vb, va) };
                    if seen.insert(key) {
                        out.seam_constraints.push(SeamConstraintPod {
                            v_a: va,
                            v_b: vb,
                            rest_len: 0.0,
                            compliance: teeth_comp,
                            tension_ratio: 1.0,
                            sublayer_bias: 0,
                            is_elastic: 0,
                            is_taped: 1,
                            weld_ready: 1,
                            _pad: [0; 3],
                        });
                    }
                }
            }
        }

        // Stiffen zipper tape along both full edges + add subtle metallic teeth mass
        let tape_comp = (1e-6 * (10.0 / zip.tape_width_mm.max(2.0))).clamp(1e-7, 1e-5);
        for (panel_id, chain) in [(&zip.panel_a, &chain_a), (&zip.panel_b, &chain_b)] {
            let mesh = &offsets.panel_meshes[panel_id];
            let base_off = offsets.panel_vertex_offsets[panel_id];
            for w in chain.windows(2) {
                let la = (w[0].0 - base_off) as usize;
                let lb = (w[1].0 - base_off) as usize;
                let rest = dist2(mesh.uv[la], mesh.uv[lb]).max(1e-5);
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
                let mass = 0.0025 * (zip.teeth_gauge_mm / 3.0) * rest;
                out.extra_vertex_mass_kg.push((w[0].0, mass));
            }
        }
    }

    // 2. Seam Tapes: ultra-stiff edge-length reinforcement along `panel_id` / `edge_name`
    for tape in seam_tapes {
        tape.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;
        if is_panel_sewing_disabled(&tape.panel_id) {
            continue;
        }
        let er = EdgeRef::boundary(&tape.panel_id, &tape.edge_name, 0.0, 1.0);
        let chain = extract_chain_with_arclen(&tape.id, &[er], offsets, panels)?;
        let mesh = &offsets.panel_meshes[&tape.panel_id];
        let base_off = offsets.panel_vertex_offsets[&tape.panel_id];
        let tape_comp = (1e-7 * (10.0 / tape.width_mm.max(2.0))).clamp(1e-8, 1e-6);

        for w in chain.windows(2) {
            let la = (w[0].0 - base_off) as usize;
            let lb = (w[1].0 - base_off) as usize;
            let rest = dist2(mesh.uv[la], mesh.uv[lb]).max(1e-5) * tape.stretch_scale;
            out.seam_constraints.push(SeamConstraintPod {
                v_a: w[0].0,
                v_b: w[1].0,
                rest_len: rest,
                compliance: tape_comp,
                tension_ratio: tape.stretch_scale,
                sublayer_bias: 0,
                is_elastic: 0,
                is_taped: 1,
                weld_ready: 0,
                _pad: [0; 3],
            });
        }
        // 2-hop chord reinforcement prevents accordion stretch along taped edge
        for w in chain.windows(3) {
            let la = (w[0].0 - base_off) as usize;
            let lc = (w[2].0 - base_off) as usize;
            let rest = dist2(mesh.uv[la], mesh.uv[lc]).max(1e-5) * tape.stretch_scale;
            out.seam_constraints.push(SeamConstraintPod {
                v_a: w[0].0,
                v_b: w[2].0,
                rest_len: rest,
                compliance: tape_comp * 2.0,
                tension_ratio: tape.stretch_scale,
                sublayer_bias: 0,
                is_elastic: 0,
                is_taped: 1,
                weld_ready: 0,
                _pad: [0; 3],
            });
        }
    }

    // 3. Puckerings: sinusoidal rest-length contraction + alternating cross-seam micro-fold bias
    let seam_map: HashMap<&str, &SeamSpecV2> = seams.iter().map(|s| (s.id.as_str(), s)).collect();
    for puck in puckerings {
        puck.validate()
            .map_err(|e| SeamError::InvalidSpec(e.to_string()))?;
        let Some(&seam) = seam_map.get(puck.seam_id.as_str()) else {
            continue;
        };
        if puck.amplitude_mm <= 1e-6 {
            continue;
        }
        let chain_m = extract_chain_with_arclen(&seam.id, &seam.side_m, offsets, panels)?;
        let chain_n = extract_chain_with_arclen(&seam.id, &seam.side_n, offsets, panels)?;

        let wave_m = (puck.wavelength_mm * 0.001).max(0.003);
        let amp_ratio = (puck.amplitude_mm / puck.wavelength_mm.max(1.0)).clamp(0.01, 0.35);

        for chain in [&chain_m, &chain_n] {
            let mut arc_s = 0.0_f32;
            for w in chain.windows(2) {
                let seg_len = dist3(w[0].2, w[1].2).max(1e-5);
                let phase = 2.0 * std::f32::consts::PI * (arc_s + 0.5 * seg_len) / wave_m;
                let shrink = (1.0 - amp_ratio * (0.5 + 0.5 * phase.sin())).clamp(0.65, 1.0);
                out.seam_constraints.push(SeamConstraintPod {
                    v_a: w[0].0,
                    v_b: w[1].0,
                    rest_len: seg_len * shrink,
                    compliance: 1.5e-4,
                    tension_ratio: shrink,
                    sublayer_bias: 0,
                    is_elastic: 1,
                    is_taped: 0,
                    weld_ready: 0,
                    _pad: [0; 3],
                });
                arc_s += seg_len;
            }
        }

        // Alternating dihedral micro-wave across seam
        let mut arc_s = 0.0_f32;
        for w in chain_m.windows(2) {
            let seg_len = dist3(w[0].2, w[1].2).max(1e-4);
            let vn0 = nearest_vertex_at_u(&chain_n, w[0].1);
            let vn1 = nearest_vertex_at_u(&chain_n, w[1].1);
            if w[0].0 != w[1].0 && vn0 != vn1 && w[0].0 != vn0 && w[1].0 != vn1 {
                let phase = 2.0 * std::f32::consts::PI * (arc_s + 0.5 * seg_len) / wave_m;
                let wave_rad = (amp_ratio * 0.85) * phase.sin();
                out.seam_fold_bends.push(BendConstraintPod {
                    v: [w[0].0, w[1].0, vn0, vn1],
                    rest_angle: (std::f32::consts::PI + wave_rad).clamp(0.2, 2.0 * std::f32::consts::PI - 0.2),
                    bend_stiff: 0.04,
                    buckling_angle_rad: std::f32::consts::PI,
                    buckling_stiffness: 1.0,
                    plastic_thresh_rad: std::f32::consts::PI,
                    plastic_rate: 0.0,
                    plastic_hardening: 0.0,
                    is_seam_fold: 1,
                    fold_strength: 35.0,
                    rest_edge_len: seg_len,
                    _pad: [0.0; 2],
                });
            }
            arc_s += seg_len;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use garment_ir::{NamedEdge, NotchShape, NotchSpec};

    fn make_bodice_panel(id: &str, h: f32, armhole_len: f32) -> PanelSpecV2 {
        PanelSpecV2 {
            id: id.into(),
            fabric: "cotton_poplin".into(),
            outer_loop: vec![
                [0.0, 0.0],
                [0.24, 0.0],
                [0.24, h - armhole_len],
                [0.20, h],
                [0.08, h],
                [0.0, h - 0.04],
            ],
            named_edges: vec![
                NamedEdge {
                    name: "hem".into(),
                    vertex_indices: vec![0, 1],
                },
                NamedEdge {
                    name: "side_seam_right".into(),
                    vertex_indices: vec![1, 2],
                },
                NamedEdge {
                    name: "armhole_right".into(),
                    vertex_indices: vec![2, 3],
                },
                NamedEdge {
                    name: "shoulder_right".into(),
                    vertex_indices: vec![3, 4],
                },
                NamedEdge {
                    name: "neckline".into(),
                    vertex_indices: vec![4, 5],
                },
                NamedEdge {
                    name: "center_front".into(),
                    vertex_indices: vec![5, 0],
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn test_auto_infer_seams_matches_semantic_pairs_without_ambiguity() {
        let front = make_bodice_panel("bodice_front", 0.56, 0.22);
        let mut back = make_bodice_panel("bodice_back", 0.56, 0.22);
        // Flip back panel horizontally so side_seam/shoulder run in opposite CCW orientation
        back.outer_loop = vec![
            [0.24, 0.0],
            [0.0, 0.0],
            [0.0, 0.52],
            [0.08, 0.56],
            [0.20, 0.56],
            [0.24, 0.34],
        ];
        back.named_edges = vec![
            NamedEdge {
                name: "hem".into(),
                vertex_indices: vec![0, 1],
            },
            NamedEdge {
                name: "center_back".into(),
                vertex_indices: vec![1, 2],
            },
            NamedEdge {
                name: "neckline".into(),
                vertex_indices: vec![2, 3],
            },
            NamedEdge {
                name: "shoulder_right".into(),
                vertex_indices: vec![3, 4],
            },
            NamedEdge {
                name: "armhole_right".into(),
                vertex_indices: vec![4, 5],
            },
            NamedEdge {
                name: "side_seam_right".into(),
                vertex_indices: vec![5, 0],
            },
        ];

        let report = auto_infer_seams(&[front, back], 0.15);
        assert!(
            report.inferred_seams.len() >= 2,
            "expected at least side_seam and shoulder inferred, got {}",
            report.inferred_seams.len()
        );
        let has_side = report
            .inferred_seams
            .iter()
            .any(|s| s.id.contains("side_seam"));
        let has_shoulder = report
            .inferred_seams
            .iter()
            .any(|s| s.id.contains("shoulder"));
        assert!(has_side, "missing inferred side_seam");
        assert!(has_shoulder, "missing inferred shoulder");

        // Verify no edge is double-sewn
        let mut seen = HashSet::new();
        for s in &report.inferred_seams {
            for er in s.side_m.iter().chain(&s.side_n) {
                assert!(
                    seen.insert((er.panel.clone(), er.edge.clone())),
                    "edge {}.{} was over-sewn",
                    er.panel,
                    er.edge
                );
            }
        }
        assert!(report.length_mismatch_alerts.is_empty());
    }

    #[test]
    fn test_check_sewing_lengths_flags_over_1_inch_and_notch_parity() {
        let mut p_a = PanelSpecV2 {
            id: "front".into(),
            outer_loop: vec![[0.0, 0.0], [0.30, 0.0], [0.30, 0.50], [0.0, 0.50]],
            named_edges: vec![NamedEdge {
                name: "side".into(),
                vertex_indices: vec![1, 2],
            }],
            notches: vec![NotchSpec {
                id: "n1".into(),
                edge: "side".into(),
                u: 0.5,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 1,
                shape: NotchShape::VNotch,
            }],
            ..Default::default()
        };
        let p_b = PanelSpecV2 {
            id: "back".into(),
            outer_loop: vec![[0.0, 0.0], [0.30, 0.0], [0.30, 0.45], [0.0, 0.45]],
            named_edges: vec![NamedEdge {
                name: "side".into(),
                vertex_indices: vec![1, 2],
            }],
            notches: Vec::new(),
            ..Default::default()
        };
        let seam = SeamSpecV2 {
            id: "side_seam".into(),
            side_m: vec![EdgeRef::boundary("front", "side", 0.0, 1.0)],
            side_n: vec![EdgeRef::boundary("back", "side", 0.0, 1.0)],
            ..Default::default()
        };

        // 500 mm vs 450 mm = 50 mm > 25.4 mm AND 1 notch vs 0 notches
        let alerts = check_sewing_lengths(&[p_a.clone(), p_b], std::slice::from_ref(&seam), 25.4);
        assert_eq!(alerts.len(), 1);
        assert!((alerts[0].diff_mm - 50.0).abs() < 0.1);
        assert!(alerts[0].notch_mismatch);

        // Equal lengths (500 mm vs 500 mm) but mismatched notch count still alerts!
        let p_c = PanelSpecV2 {
            id: "back".into(),
            outer_loop: vec![[0.0, 0.0], [0.30, 0.0], [0.30, 0.50], [0.0, 0.50]],
            named_edges: vec![NamedEdge {
                name: "side".into(),
                vertex_indices: vec![1, 2],
            }],
            notches: vec![NotchSpec {
                id: "n2".into(),
                edge: "side".into(),
                u: 0.5,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 2,
                shape: NotchShape::VNotch,
            }],
            ..Default::default()
        };
        let alerts2 = check_sewing_lengths(&[p_a.clone(), p_c], std::slice::from_ref(&seam), 25.4);
        assert_eq!(alerts2.len(), 1);
        assert!(alerts2[0].diff_mm < 0.1);
        assert!(alerts2[0].notch_mismatch);

        // Equal lengths + matching notch count/position produces zero alerts
        p_a.notches[0].count = 2;
        let p_d = PanelSpecV2 {
            id: "back".into(),
            outer_loop: vec![[0.0, 0.0], [0.30, 0.0], [0.30, 0.50], [0.0, 0.50]],
            named_edges: vec![NamedEdge {
                name: "side".into(),
                vertex_indices: vec![1, 2],
            }],
            notches: vec![NotchSpec {
                id: "n2".into(),
                edge: "side".into(),
                u: 0.5,
                depth_mm: 4.0,
                width_mm: 3.0,
                count: 2,
                shape: NotchShape::VNotch,
            }],
            ..Default::default()
        };
        let alerts3 = check_sewing_lengths(&[p_a, p_d], &[seam], 25.4);
        assert!(alerts3.is_empty());
    }
}
