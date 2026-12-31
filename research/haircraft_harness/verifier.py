# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCraft-Harness v3 Multi-Dimensional 3D+2D Anti-Hacking Verifier & Offline 3D GT Auditor.

Strictly enforces ZERO 3D GT leakage during inference / RLVR rollouts:
  - `verify_program_stage(model, obs_2d)` inspects ONLY the compiled 3D mesh produced
    by the Agent + 2D reference masks & cameras + canonical skull ellipsoid.
  - Emits typed `DiagnosticReport` (`schema = "haircraft.v3"`, aligned with `mrelay.rsi.v2`)
    with named clump IDs, localized directional error hints, and explicit anti-hacking gates.
  - `audit_against_gt_3d_offline(model, gt_verts, gt_faces)` is strictly post-hoc for
    benchmarking on Tier-A VRM ground truth.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from .geometry_engine import CompiledClump, CompiledHairModel
from .schema import SkullFrame
from .som_renderer import project_points_ortho, rasterize_model_view


@dataclass
class DiagnosticIssue:
    """Single actionable 3D geometric, topological, structural, or visual defect."""

    stage: str       # "topology" | "collision" | "structure" | "silhouette" | "bangs" | "normal"
    object: str      # exact clump id (e.g. "Bangs_C1") or view/assembly name
    code: str
    severity: str    # "blocking" | "warning" | "info"
    count: int
    metric: float
    threshold: float
    fix_operator: str
    fix_hint: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticReport:
    """Typed JSON diagnostic contract (`haircraft.v3`, compatible with `mrelay.rsi.v2`)."""

    schema: str = "haircraft.v3"
    character_id: str = ""
    stage: str = "macro"
    passed: bool = False
    stage_ready_to_advance: bool = False
    blocking_count: int = 0
    warning_count: int = 0
    reward: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    gates: Dict[str, bool] = field(default_factory=dict)
    issues: List[DiagnosticIssue] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    timestamp_ms: float = field(default_factory=lambda: time.time() * 1000.0)

    def signature(self) -> str:
        codes = sorted({f"{i.stage}:{i.code}" for i in self.issues if i.severity in ("blocking", "warning")})
        if not codes:
            return "CLEAN"
        raw = f"{self.stage}|" + "|".join(codes)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12] + ":" + ",".join(codes[:4])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["signature"] = self.signature()
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


# ---------------------------------------------------------------------------
# 1. Exact 3D Topology, Skull Clearance, Inter-Clump Clash & Smoothness Audits
# ---------------------------------------------------------------------------
def audit_mesh_topology(verts: np.ndarray, faces: np.ndarray) -> Dict[str, Any]:
    """Check finite coords, degenerate faces, non-manifold edges, and winding conflicts."""
    if len(verts) == 0 or len(faces) == 0:
        return {
            "finite": True,
            "n_degenerate": 0,
            "n_non_manifold_edges": 0,
            "n_winding_conflicts": 0,
            "passed": False,
        }
    finite = bool(np.all(np.isfinite(verts)))
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    n_deg = int(np.sum(areas < 1e-12))

    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    dir_e = np.vstack([e01, e12, e20])
    undir_e = np.sort(dir_e, axis=1)
    n_max = int(faces.max()) + 1
    u_keys = undir_e[:, 0].astype(np.int64) * n_max + undir_e[:, 1].astype(np.int64)
    _, counts = np.unique(u_keys, return_counts=True)
    n_non_manifold = int(np.sum(counts > 2))

    d_keys = dir_e[:, 0].astype(np.int64) * n_max + dir_e[:, 1].astype(np.int64)
    _, d_counts = np.unique(d_keys, return_counts=True)
    n_winding = int(np.sum(d_counts > 1))

    return {
        "finite": finite,
        "n_degenerate": n_deg,
        "n_non_manifold_edges": n_non_manifold,
        "n_winding_conflicts": n_winding,
        "passed": finite and n_deg == 0 and n_non_manifold == 0 and n_winding == 0,
    }


def audit_skull_penetration(
    model: CompiledHairModel,
    margin_m: float = 0.0005,
) -> Tuple[float, int, List[Tuple[str, int]]]:
    """Check vertex penetration inside the canonical skull ellipsoid (head Z band)."""
    c = np.asarray(model.program.skull.center_m, dtype=np.float64)
    r = np.maximum(np.asarray(model.program.skull.radii_m, dtype=np.float64) - margin_m, 0.02)
    z_floor = c[2] - model.program.skull.radii_m[2] * 1.12

    total_v = 0
    total_pen = 0
    offenders: List[Tuple[str, int]] = []
    for part in model.parts:
        v = part.vertices
        if len(v) == 0:
            continue
        total_v += len(v)
        q = (v - c[None, :]) / r[None, :]
        in_skull = (v[:, 2] >= z_floor) & (np.linalg.norm(q, axis=1) < 1.0)
        n_pen = int(np.sum(in_skull))
        if n_pen > 0:
            total_pen += n_pen
            offenders.append((part.id, n_pen))

    pct = (100.0 * total_pen / max(total_v, 1))
    return pct, total_pen, offenders


def audit_inter_clump_clashes(
    model: CompiledHairModel,
    min_spine_sep_mm: float = 6.0,
) -> Tuple[float, List[Tuple[str, str, float]]]:
    """Detect clumps whose mid-to-tip bodies collide tightly (overlapping spines in same layer)."""
    clumps = [p for p in model.clump_parts() if p.spine_pts is not None and len(p.spine_pts) >= 6]
    if len(clumps) < 2:
        return 0.0, []

    # Exclude root region (s < 0.25) where clumps naturally originate near the parting line
    bodies = [p.spine_pts[len(p.spine_pts) // 4 :] for p in clumps]
    clashing_pairs: List[Tuple[str, str, float]] = []
    clashing_clumps = set()
    thr_m = min_spine_sep_mm * 1e-3

    for i in range(len(clumps)):
        ci = clumps[i]
        spec_i = model.program.get_clump(ci.id)
        bi = bodies[i]
        tree_i = cKDTree(bi)
        for j in range(i + 1, len(clumps)):
            cj = clumps[j]
            spec_j = model.program.get_clump(cj.id)
            # Only flag severe clashes if widths actually overlap significantly
            d, _ = tree_i.query(bodies[j], k=1)
            min_d = float(np.min(d))
            frac_close = float(np.mean(d < thr_m))
            if min_d < thr_m and frac_close >= 0.35:
                # Check if same layer_rank makes it worse
                same_layer = (spec_i is not None and spec_j is not None and spec_i.layer_rank == spec_j.layer_rank)
                if same_layer or min_d < 0.0035:
                    clashing_pairs.append((ci.id, cj.id, min_d * 1000.0))
                    clashing_clumps.add(ci.id)
                    clashing_clumps.add(cj.id)

    clash_pct = 100.0 * len(clashing_clumps) / max(len(clumps), 1)
    return clash_pct, clashing_pairs


def audit_clump_smoothness(model: CompiledHairModel) -> Dict[str, Any]:
    """Compute exact C2 tangent turning, zigzag sign-flips, and binormal twist across clumps."""
    zigzags, twists, max_turns = [], [], []
    bad_clumps: List[Tuple[str, float, float]] = []

    for part in model.clump_parts():
        pts = part.spine_pts
        B = part.spine_B
        if pts is None or B is None or len(pts) < 5:
            continue
        segs = np.diff(pts, axis=0)
        lens = np.linalg.norm(segs, axis=1)
        u = segs / np.maximum(lens[:, None], 1e-9)
        dots = np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)
        turns = np.degrees(np.arccos(dots))

        # Curvature sign-flip (zigzag) rate via cross-product continuity
        cr = np.cross(u[:-1], u[1:])
        cr_n = np.linalg.norm(cr, axis=1)
        valid_cr = cr_n > 1e-4
        zz = 0.0
        if np.sum(valid_cr) >= 2:
            cr_u = cr[valid_cr] / cr_n[valid_cr, None]
            zz = float(np.mean(np.sum(cr_u[:-1] * cr_u[1:], axis=1) < 0.0))

        b_dots = np.clip(np.sum(B[:-1] * B[1:], axis=1), -1.0, 1.0)
        tw = float(np.mean(np.degrees(np.arccos(b_dots))))
        mt = float(np.max(turns)) if len(turns) else 0.0

        zigzags.append(zz)
        twists.append(tw)
        max_turns.append(mt)
        if zz > 0.15 or tw > 8.0 or mt > 38.0:
            bad_clumps.append((part.id, zz, tw))

    return {
        "zigzag_rate": float(np.mean(zigzags)) if zigzags else 0.0,
        "binorm_twist_deg": float(np.mean(twists)) if twists else 0.0,
        "max_turn_deg": float(np.max(max_turns)) if max_turns else 0.0,
        "bad_clumps": bad_clumps,
    }


def audit_normal_smoothness(model: CompiledHairModel) -> Dict[str, float]:
    """Check custom normal smoothness across shared edges (evaluates cel-shading cleanliness)."""
    jumps = []
    for part in model.clump_parts():
        F = part.faces
        N = part.custom_normals
        if len(F) == 0 or len(N) == 0:
            continue
        # Edge pairs within each triangle
        d01 = np.clip(np.sum(N[F[:, 0]] * N[F[:, 1]], axis=1), -1.0, 1.0)
        d12 = np.clip(np.sum(N[F[:, 1]] * N[F[:, 2]], axis=1), -1.0, 1.0)
        d20 = np.clip(np.sum(N[F[:, 2]] * N[F[:, 0]], axis=1), -1.0, 1.0)
        ang = np.degrees(np.arccos(np.concatenate([d01, d12, d20])))
        jumps.append(float(np.mean(ang)))
    return {
        "mean_edge_normal_jump_deg": float(np.mean(jumps)) if jumps else 0.0,
        "proxy_blend_weight": float(model.program.normal_proxy.blend_weight if model.program.normal_proxy.proxy_mode != "none" else 0.0),
    }


# ---------------------------------------------------------------------------
# 2. Multi-View Silhouette, Geometry-Matters L_DT & Bangs Contour Diagnostics
# ---------------------------------------------------------------------------
def compute_mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter / union) if union > 0 else 1.0


def compute_dt_attraction_loss(pred_mask: np.ndarray, ref_mask: np.ndarray, dilate_r: int = 2, lam_in: float = 4.0) -> float:
    """Geometry Matters (arXiv:2605.30093 Sec 3.1) normalized Distance-Transform attraction loss."""
    H, W = ref_mask.shape
    diag2 = float(H * H + W * W)
    m_tilde = binary_dilation(ref_mask, iterations=dilate_r) if dilate_r > 0 else ref_mask
    d_out = distance_transform_edt(~m_tilde)
    d_in = distance_transform_edt(m_tilde)
    d_out2 = (d_out * d_out) / diag2
    d_in2 = (d_in * d_in) / diag2

    pred_f = pred_mask.astype(np.float64)
    outside_pen = float(np.sum(pred_f * d_out2)) / max(float(np.sum(pred_f)), 1.0)
    uncovered_pen = float(np.sum((1.0 - pred_f) * d_in2)) / max(float(np.sum(m_tilde)), 1.0)
    return outside_pen + lam_in * uncovered_pen


def compute_bangs_contour_metrics(
    pred_front_mask: np.ndarray,
    ref_front_mask: np.ndarray,
    camera: Dict[str, Any],
    skull: SkullFrame,
) -> Tuple[float, float]:
    """Compare forehead bangs lower hem contour inside the front skull framing window."""
    c = np.asarray(skull.center_m, dtype=np.float64)
    r = np.asarray(skull.radii_m, dtype=np.float64)
    # Project forehead bounding box: x in [-0.78*rx, +0.78*rx], z in [cz - 0.55*rz, cz + 0.95*rz]
    corners = np.array(
        [
            [c[0] - 0.78 * r[0], c[1] - r[1], c[2] + 0.95 * r[2]],
            [c[0] + 0.78 * r[0], c[1] - r[1], c[2] - 0.55 * r[2]],
        ],
        dtype=np.float64,
    )
    px, py, _ = project_points_ortho(corners, camera)
    H, W = ref_front_mask.shape
    x0 = max(0, int(round(min(px[0], px[1]))))
    x1 = min(W - 1, int(round(max(px[0], px[1]))))
    y0 = max(0, int(round(min(py[0], py[1]))))
    y1 = min(H - 1, int(round(max(py[0], py[1]))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0, 25.0

    def _hem_curve(m: np.ndarray) -> np.ndarray:
        sub = m[y0 : y1 + 1, x0 : x1 + 1]
        cols = sub.shape[1]
        hem = np.full(cols, np.nan, dtype=np.float64)
        for j in range(cols):
            ys = np.where(sub[:, j])[0]
            if len(ys) > 0:
                # Lowest hair pixel within forehead band (first contiguous top-down run)
                # Use highest continuous segment from crown to avoid chin/back-hair leakage
                gaps = np.where(np.diff(ys) > 4)[0]
                end_y = ys[gaps[0]] if len(gaps) > 0 else ys[-1]
                hem[j] = float(end_y)
        return hem

    h_ref = _hem_curve(ref_front_mask)
    h_pred = _hem_curve(pred_front_mask)
    valid = np.isfinite(h_ref) & np.isfinite(h_pred)
    if int(np.sum(valid)) < 6:
        return 0.0, 25.0
    a = h_ref[valid]
    b = h_pred[valid]
    mae = float(np.mean(np.abs(a - b)))
    sa, sb = float(np.std(a)), float(np.std(b))
    corr = float(np.corrcoef(a, b)[0, 1]) if (sa > 1e-4 and sb > 1e-4) else (1.0 if mae < 3.0 else 0.0)
    return corr, mae


def locate_view_error_quadrants(pred_mask: np.ndarray, ref_mask: np.ndarray) -> Dict[str, Any]:
    """Identify localized missing/overshoot quadrants so the Agent knows WHERE to edit."""
    ys, xs = np.where(ref_mask | pred_mask)
    if len(ys) == 0:
        return {"worst_missing_sector": "none", "worst_missing_pct": 0.0, "worst_over_sector": "none", "worst_over_pct": 0.0}
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    ref_area = max(int(np.sum(ref_mask)), 1)

    sectors = {
        "upper_left": (slice(0, int(cy)), slice(0, int(cx))),
        "upper_right": (slice(0, int(cy)), slice(int(cx), ref_mask.shape[1])),
        "lower_left": (slice(int(cy), ref_mask.shape[0]), slice(0, int(cx))),
        "lower_right": (slice(int(cy), ref_mask.shape[0]), slice(int(cx), ref_mask.shape[1])),
    }
    miss_m = ref_mask & (~pred_mask)
    over_m = pred_mask & (~ref_mask)

    best_miss = ("none", 0.0)
    best_over = ("none", 0.0)
    for sname, (sy, sx) in sectors.items():
        mp = 100.0 * float(np.sum(miss_m[sy, sx])) / ref_area
        op = 100.0 * float(np.sum(over_m[sy, sx])) / ref_area
        if mp > best_miss[1]:
            best_miss = (sname, mp)
        if op > best_over[1]:
            best_over = (sname, op)

    return {
        "worst_missing_sector": best_miss[0],
        "worst_missing_pct": round(best_miss[1], 2),
        "worst_over_sector": best_over[0],
        "worst_over_pct": round(best_over[1], 2),
    }


# ---------------------------------------------------------------------------
# 3. Main Staged Verifier (ZERO 3D GT Leakage)
# ---------------------------------------------------------------------------
def verify_program_stage(
    model: CompiledHairModel,
    views_obs: Dict[str, Dict[str, Any]],
    cached_renders: Optional[Dict[str, Dict[str, Any]]] = None,
) -> DiagnosticReport:
    """Run full 4-dimensional anti-hacking 3D+2D verification strictly without 3D GT access."""
    prog = model.program
    stage = prog.stage
    issues: List[DiagnosticIssue] = []
    recs: List[str] = []

    # --- Dimension 1: 3D Topology, Skull Clearance, Clashes, Smoothness ---
    v_all, f_all, _ = model.combined_mesh(include_base=True)
    topo = audit_mesh_topology(v_all, f_all)
    if not topo["passed"]:
        issues.append(
            DiagnosticIssue(
                stage="topology",
                object="HairAssembly",
                code="NON_MANIFOLD_OR_DEGENERATE",
                severity="blocking",
                count=topo["n_non_manifold_edges"] + topo["n_degenerate"] + topo["n_winding_conflicts"],
                metric=float(topo["n_non_manifold_edges"] + topo["n_degenerate"]),
                threshold=0.0,
                fix_operator="rollback",
                fix_hint="Non-manifold edge, winding conflict, or degenerate triangle detected; rollback last edit.",
            )
        )

    pen_pct, pen_cnt, pen_offenders = audit_skull_penetration(model)
    if pen_pct > 0.5:
        top_obj = pen_offenders[0][0] if pen_offenders else "HairAssembly"
        issues.append(
            DiagnosticIssue(
                stage="collision",
                object=top_obj,
                code="SKULL_PENETRATION",
                severity="blocking",
                count=pen_cnt,
                metric=round(pen_pct, 3),
                threshold=0.5,
                fix_operator="edit_clump",
                fix_hint=f"Clump '{top_obj}' penetrates skull ({pen_cnt} verts); increase loft_mm or layer_rank.",
            )
        )
        recs.append(f"edit_clump(id='{top_obj}', delta_loft_mm=+4.0)")

    clash_pct, clash_pairs = audit_inter_clump_clashes(model)
    if clash_pct > 25.0 and len(clash_pairs) > 0:
        a, b, sep = clash_pairs[0]
        issues.append(
            DiagnosticIssue(
                stage="collision",
                object=f"{a}<->{b}",
                code="INTER_CLUMP_CLASH",
                severity="warning" if stage == "macro" else "blocking",
                count=len(clash_pairs),
                metric=round(clash_pct, 2),
                threshold=25.0,
                fix_operator="edit_clump",
                fix_hint=f"Clumps '{a}' and '{b}' collide (min_sep={sep:.1f}mm); stagger z_bias_mm or layer_rank.",
            )
        )
        recs.append(f"edit_clump(id='{b}', delta_z_bias_mm=+3.5)")

    smooth = audit_clump_smoothness(model)
    if smooth["zigzag_rate"] > 0.12 or smooth["binorm_twist_deg"] > 7.5:
        bad_id = smooth["bad_clumps"][0][0] if smooth["bad_clumps"] else "HairAssembly"
        issues.append(
            DiagnosticIssue(
                stage="topology",
                object=bad_id,
                code="CURVE_JITTER_OR_TWIST",
                severity="blocking",
                count=len(smooth["bad_clumps"]),
                metric=round(max(smooth["zigzag_rate"], smooth["binorm_twist_deg"] / 60.0), 4),
                threshold=0.12,
                fix_operator="edit_clump",
                fix_hint=f"Clump '{bad_id}' shows excessive curvature flip or twist; reduce wave_amp_mm or tilt_deg.",
            )
        )

    # --- Dimension 2: Sculptural Structure & Anti-Hacking Guards ---
    clump_parts = model.clump_parts()
    n_clumps = len(clump_parts)
    n_wisps = sum(1 for p in clump_parts if p.is_wisp)
    non_wisp_specs = [c for c in prog.clumps if not c.is_wisp]
    med_width_mm = float(np.median([c.width_mm for c in non_wisp_specs])) if non_wisp_specs else 0.0

    total_clump_area = sum(p.area_cm2 for p in clump_parts)
    base_area = sum(p.area_cm2 for p in model.parts if p.is_base_volume)
    total_area = total_clump_area + base_area
    max_clump_part = max(clump_parts, key=lambda p: p.area_cm2) if clump_parts else None
    max_clump_pct = (100.0 * max_clump_part.area_cm2 / max(total_clump_area, 1e-6)) if max_clump_part else 100.0
    base_pct = (100.0 * base_area / max(total_area, 1e-6)) if total_area > 0 else 100.0

    # Stage count bounds (anti-empty + anti-pointcloud-strip-explosion)
    stage_bounds = {
        "blueprint": (0, 65),
        "macro": (4, 18),
        "primary": (12, 45),
        "detail": (12, 65),
        "done": (12, 65),
    }
    lo_c, hi_c = stage_bounds.get(stage, (4, 65))
    count_ok = (lo_c <= n_clumps <= hi_c)
    if not count_ok and stage != "blueprint":
        code = "TOO_FEW_CLUMPS" if n_clumps < lo_c else "STRIP_EXPLOSION_HACK"
        hint = (
            f"Stage '{stage}' requires {lo_c}..{hi_c} clumps (got {n_clumps}); "
            + ("add primary macro clumps." if n_clumps < lo_c else "merge or remove fragmented strips.")
        )
        issues.append(
            DiagnosticIssue(
                stage="structure",
                object="HairAssembly",
                code=code,
                severity="blocking",
                count=n_clumps,
                metric=float(n_clumps),
                threshold=float(lo_c if n_clumps < lo_c else hi_c),
                fix_operator="add_clump" if n_clumps < lo_c else "remove_clump",
                fix_hint=hint,
            )
        )

    # Anti-monolithic-helmet check
    helmet_limit = 34.0 if stage == "macro" else 24.0
    if max_clump_part is not None and n_clumps >= 4 and max_clump_pct > helmet_limit:
        issues.append(
            DiagnosticIssue(
                stage="structure",
                object=max_clump_part.id,
                code="MONOLITHIC_HELMET_CLUMP",
                severity="blocking",
                count=1,
                metric=round(max_clump_pct, 2),
                threshold=helmet_limit,
                fix_operator="split_clump",
                fix_hint=f"Clump '{max_clump_part.id}' dominates {max_clump_pct:.1f}% of clump area (> {helmet_limit:.0f}%); split_clump into sub-locks.",
            )
        )
        recs.append(f"split_clump(source_id='{max_clump_part.id}', n_splits=2)")

    if n_clumps >= 4 and base_pct > 38.0:
        issues.append(
            DiagnosticIssue(
                stage="structure",
                object="__BaseVolume__",
                code="BASE_HELMET_DOMINANCE",
                severity="blocking",
                count=1,
                metric=round(base_pct, 2),
                threshold=38.0,
                fix_operator="add_clump",
                fix_hint=f"Base scalp volume is {base_pct:.1f}% of total area (>38%); sculpt real hair clumps instead of relying on base dome.",
            )
        )

    if len(non_wisp_specs) >= 6 and med_width_mm < 12.0:
        issues.append(
            DiagnosticIssue(
                stage="structure",
                object="HairAssembly",
                code="THIN_STRIP_DEGENERATION",
                severity="blocking",
                count=len(non_wisp_specs),
                metric=round(med_width_mm, 2),
                threshold=12.0,
                fix_operator="edit_clump",
                fix_hint=f"Median primary clump width is {med_width_mm:.1f}mm (<12mm); use bold sculptural clumps, not thin strips.",
            )
        )

    # --- Dimension 3: Multi-View Silhouette, L_DT & Bangs Rhythm ---
    view_weights = {"front_0deg": 0.34, "left_90deg": 0.22, "right_270deg": 0.22, "back_180deg": 0.22}
    ious: Dict[str, float] = {}
    dts: Dict[str, float] = {}
    loc_diags: Dict[str, Dict[str, Any]] = {}
    bangs_r, bangs_mae = 0.0, 25.0

    for vname, w in view_weights.items():
        if vname not in views_obs:
            continue
        vobs = views_obs[vname]
        ref_m = np.asarray(vobs["hair_mask"], dtype=bool)
        if cached_renders is not None and vname in cached_renders:
            ren = cached_renders[vname]
        else:
            ren = rasterize_model_view(
                model,
                vobs["camera"],
                include_base=True,
                occlude_with_skull=bool(vobs.get("occlude_with_skull", True)),
                occluder_mask=vobs.get("occluder_mask"),
            )
        pred_m = ren.get("visible_mask", ren["mask"])
        ious[vname] = compute_mask_iou(pred_m, ref_m)
        dts[vname] = compute_dt_attraction_loss(pred_m, ref_m, dilate_r=2, lam_in=4.0)
        loc_diags[vname] = locate_view_error_quadrants(pred_m, ref_m)
        if vname == "front_0deg":
            bangs_r, bangs_mae = compute_bangs_contour_metrics(pred_m, ref_m, vobs["camera"], prog.skull)

    if ious:
        w_sum = sum(view_weights[v] for v in ious)
        weighted_iou = sum(view_weights[v] * ious[v] for v in ious) / max(w_sum, 1e-6)
        mean_dt = sum(view_weights[v] * dts[v] for v in dts) / max(w_sum, 1e-6)
    else:
        weighted_iou = 0.0
        mean_dt = 1.0

    iou_thr = 0.62 if stage == "macro" else (0.70 if stage == "primary" else 0.72)
    if stage != "blueprint" and weighted_iou < iou_thr:
        worst_v = min(ious, key=lambda k: ious[k]) if ious else "front_0deg"
        ld = loc_diags.get(worst_v, {})
        sec = ld.get("worst_missing_sector", "lower")
        issues.append(
            DiagnosticIssue(
                stage="silhouette",
                object=worst_v,
                code="SILHOUETTE_UNDER_ALIGNED",
                severity="blocking",
                count=1,
                metric=round(weighted_iou, 4),
                threshold=iou_thr,
                fix_operator="edit_clump",
                fix_hint=(
                    f"4-view weighted IoU={weighted_iou:.3f} < {iou_thr:.2f}. Worst view '{worst_v}' "
                    f"(IoU={ious.get(worst_v, 0.0):.3f}): missing {ld.get('worst_missing_pct', 0.0):.1f}% in {sec}, "
                    f"overshoot {ld.get('worst_over_pct', 0.0):.1f}% in {ld.get('worst_over_sector', 'none')}."
                ),
            )
        )
        recs.append(f"Adjust clumps covering {worst_v}:{sec}")

    if stage in ("primary", "detail", "done") and (bangs_r < 0.35 and bangs_mae > 14.0):
        issues.append(
            DiagnosticIssue(
                stage="bangs",
                object="front_0deg:bangs",
                code="BANGS_CONTOUR_MISMATCH",
                severity="warning",
                count=1,
                metric=round(bangs_r, 3),
                threshold=0.35,
                fix_operator="edit_clump",
                fix_hint=f"Forehead bangs rhythm mismatch (r={bangs_r:.2f}, MAE={bangs_mae:.1f}px); refine bangs clump lengths & splits.",
            )
        )

    # --- Dimension 4: Custom Normal Proxy Smoothness ---
    nrm_audit = audit_normal_smoothness(model)
    normal_ok = True
    if stage in ("detail", "done") and nrm_audit["proxy_blend_weight"] < 0.25:
        normal_ok = False
        issues.append(
            DiagnosticIssue(
                stage="normal",
                object="HairAssembly",
                code="NORMAL_PROXY_DISABLED",
                severity="blocking",
                count=1,
                metric=nrm_audit["proxy_blend_weight"],
                threshold=0.25,
                fix_operator="set_normal_proxy",
                fix_hint="Enable smooth normal proxy transfer (blend_weight >= 0.50) for cohesive anime cel shading.",
            )
        )
        recs.append("set_normal_proxy(proxy_mode='spherical_head', blend_weight=0.65)")

    if stage in ("detail", "done") and n_wisps < 2:
        issues.append(
            DiagnosticIssue(
                stage="structure",
                object="HairAssembly",
                code="MISSING_SILHOUETTE_WISPS",
                severity="warning",
                count=n_wisps,
                metric=float(n_wisps),
                threshold=2.0,
                fix_operator="add_wisp",
                fix_hint="Add 2..10 silhouette-breaking fine wisps (add_wisp) after primary clumps are locked.",
            )
        )

    # --- Aggregate Gates & Composite RLVR Reward ---
    gates = {
        "topology_valid": bool(topo["passed"]),
        "zero_skull_penetration": bool(pen_pct <= 0.5),
        "smooth_curves": bool(smooth["zigzag_rate"] <= 0.12 and smooth["binorm_twist_deg"] <= 7.5),
        "clump_count_in_stage_bounds": bool(count_ok),
        "anti_helmet": bool(max_clump_pct <= helmet_limit and base_pct <= 38.0),
        "anti_strip_patch": bool(len(non_wisp_specs) < 6 or med_width_mm >= 12.0),
        "silhouette_aligned": bool(weighted_iou >= iou_thr),
        "normal_proxy_ready": bool(normal_ok),
    }
    blocking_cnt = sum(1 for i in issues if i.severity == "blocking")
    warning_cnt = sum(1 for i in issues if i.severity == "warning")
    passed = (blocking_cnt == 0)

    # Smooth bounded RLVR reward in [0, 1] combining silhouette, L_DT, bangs, smoothness & structure
    dt_score = float(np.exp(-18.0 * mean_dt))
    bangs_score = 0.5 * max(0.0, bangs_r) + 0.5 * float(np.exp(-bangs_mae / 18.0))
    smooth_score = max(0.0, 1.0 - smooth["zigzag_rate"] * 3.0) * max(0.0, 1.0 - smooth["binorm_twist_deg"] / 25.0)
    struct_pen = 0.12 * blocking_cnt + 0.03 * warning_cnt
    reward = float(
        np.clip(
            0.44 * weighted_iou + 0.22 * dt_score + 0.16 * bangs_score + 0.18 * smooth_score - struct_pen,
            0.0,
            1.0,
        )
    )

    metrics = {
        "weighted_4v_iou": round(weighted_iou, 4),
        "front_iou": round(ious.get("front_0deg", 0.0), 4),
        "left_iou": round(ious.get("left_90deg", 0.0), 4),
        "right_iou": round(ious.get("right_270deg", 0.0), 4),
        "back_iou": round(ious.get("back_180deg", 0.0), 4),
        "dt_loss": round(mean_dt, 5),
        "bangs_r": round(bangs_r, 4),
        "bangs_mae_px": round(bangs_mae, 2),
        "n_clumps": float(n_clumps),
        "n_wisps": float(n_wisps),
        "median_primary_width_mm": round(med_width_mm, 2),
        "max_clump_area_pct": round(max_clump_pct, 2),
        "base_volume_area_pct": round(base_pct, 2),
        "skull_penetration_pct": round(pen_pct, 3),
        "inter_clump_clash_pct": round(clash_pct, 2),
        "zigzag_rate": round(smooth["zigzag_rate"], 4),
        "binorm_twist_deg": round(smooth["binorm_twist_deg"], 3),
        "max_turn_deg": round(smooth["max_turn_deg"], 2),
        "mean_edge_normal_jump_deg": round(nrm_audit["mean_edge_normal_jump_deg"], 2),
        "normal_proxy_blend": round(nrm_audit["proxy_blend_weight"], 2),
    }

    return DiagnosticReport(
        schema="haircraft.v3",
        character_id=prog.character_id,
        stage=stage,
        passed=passed,
        stage_ready_to_advance=passed,
        blocking_count=blocking_cnt,
        warning_count=warning_cnt,
        reward=round(reward, 4),
        metrics=metrics,
        gates=gates,
        issues=issues,
        recommended_actions=recs,
    )


# ---------------------------------------------------------------------------
# 4. Separate Post-Hoc Offline 3D GT Auditor (NEVER called inside HairCraftEnv)
# ---------------------------------------------------------------------------
def _sample_mesh_surface(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray, n_pts: int = 8000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / max(float(np.sum(areas)), 1e-12)
    idx = rng.choice(len(faces), size=n_pts, p=probs)
    r1 = np.sqrt(rng.random(n_pts))
    r2 = rng.random(n_pts)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[idx] + w1[:, None] * v1[idx] + w2[:, None] * v2[idx]
    n0, n1, n2 = normals[faces[idx, 0]], normals[faces[idx, 1]], normals[faces[idx, 2]]
    nrm = w0[:, None] * n0 + w1[:, None] * n1 + w2[:, None] * n2
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return pts, nrm


def audit_against_gt_3d_offline(
    model: CompiledHairModel,
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    n_samples: int = 8000,
) -> Dict[str, float]:
    """Post-hoc 3D evaluation vs GT hair mesh (World Chamfer mm, F-Score@10mm, Normal Error deg)."""
    pv, pf, pn = model.combined_mesh(include_base=True)
    if len(pv) == 0 or len(pf) == 0 or len(gt_verts) == 0 or len(gt_faces) == 0:
        return {"world_cd_mm": 999.0, "world_f10": 0.0, "world_nrm_deg": 90.0}

    # Compute GT vertex normals
    v0, v1, v2 = gt_verts[gt_faces[:, 0]], gt_verts[gt_faces[:, 1]], gt_verts[gt_faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    gn = np.zeros_like(gt_verts, dtype=np.float64)
    np.add.at(gn, gt_faces[:, 0], fn)
    np.add.at(gn, gt_faces[:, 1], fn)
    np.add.at(gn, gt_faces[:, 2], fn)
    gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-9)

    p_pts, p_nrm = _sample_mesh_surface(pv, pf, pn, n_pts=n_samples, seed=42)
    g_pts, g_nrm = _sample_mesh_surface(gt_verts, gt_faces, gn, n_pts=n_samples, seed=43)

    t_p = cKDTree(p_pts)
    t_g = cKDTree(g_pts)
    d_pg, idx_pg = t_g.query(p_pts, k=1)
    d_gp, idx_gp = t_p.query(g_pts, k=1)

    cd_mm = 0.5 * (float(np.mean(d_pg)) + float(np.mean(d_gp))) * 1000.0
    prec10 = float(np.mean(d_pg <= 0.010))
    rec10 = float(np.mean(d_gp <= 0.010))
    f10 = (2.0 * prec10 * rec10 / (prec10 + rec10)) if (prec10 + rec10) > 1e-9 else 0.0

    ang_pg = np.degrees(np.arccos(np.clip(np.abs(np.sum(p_nrm * g_nrm[idx_pg], axis=1)), 0.0, 1.0)))
    ang_gp = np.degrees(np.arccos(np.clip(np.abs(np.sum(g_nrm * p_nrm[idx_gp], axis=1)), 0.0, 1.0)))
    nrm_deg = 0.5 * (float(np.mean(ang_pg)) + float(np.mean(ang_gp)))

    return {
        "world_cd_mm": round(cd_mm, 3),
        "world_f10": round(f10, 4),
        "world_nrm_deg": round(nrm_deg, 2),
    }
