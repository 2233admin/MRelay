#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCard-IR v2: Invertible Control-Point Hair-Card Representation & Data RSI Tokenizer.

Bridges artist-crafted 3D anime hair meshes (VRM / Blender Curve+Bevel) and structured
AI generation / RLVR environments (inspired by CHARM SIGGRAPH Asia 2025 & HairDeck 2026):
  1. HairCardToken / HairstyleIR:
     Compact, artist-editable per-lock control-point schema:
       - K=10 longitudinal control stations (s in [0, 1], root -> tip)
       - Per-station 3D centerline (x, y, z), outward normal frame (nx, ny, nz),
         asymmetric half-widths (w_left, w_right), outer ridge arch (arch_out),
         edge curl offset (arch_edge), and inner back thickness (arch_in)
       - Cross-section type ('closed_diamond' | 'curved_ribbon'), tier ('macro'|'medium'|'fine'),
         and anatomical zone ('bangs'|'side'|'crown'|'back'|'appendage').
  2. tokenize_hair_mesh_to_ir():
     Decomposes any real VRM hair mesh into canonical HairCardToken sequences using
     geodesic root-to-tip parameterization (handles curled/twisted locks without PCA foldback)
     and automatic transverse sub-slicing for fused wide back curtains.
     Produces verified Data RSI artist demonstration datasets directly from real VRMs.
  3. decode_ir_to_parts():
     Pure parametric spline decoder reconstructing clean manifold MeshParts strictly from
     HairstyleIR tokens (zero raw GT vertices retained).
  4. export_ir_to_blender_script():
     Emits a standalone headless Blender `bpy` script converting HairstyleIR tokens into
     native Blender Curve + Bevel hair-card objects with @kensyouen_Y NPR custom-normal transfer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from unit_pipeline.geom_core import MeshPart, compute_vertex_normals
from unit_pipeline.unit0_decomposer import PART_HAIR


# ---------------------------------------------------------------------------
# 1. Compact Control-Point Hair-Card IR Schema
# ---------------------------------------------------------------------------
@dataclass
class HairCardToken:
    """Single canonical stylized anime hair card encoded as K control stations."""

    card_id: int
    tier: str  # "macro" | "medium" | "fine"
    zone: str  # "bangs" | "side" | "crown" | "back" | "appendage"
    cross_section: str  # "closed_diamond" | "curved_ribbon"
    centers_m: List[List[float]]  # (K, 3) 3D centerline control points
    normals: List[List[float]]  # (K, 3) outward unit normal frame at each station
    w_left_m: List[float]  # (K,) <= 0 left transverse extent along binormal B
    w_right_m: List[float]  # (K,) >= 0 right transverse extent along binormal B
    arch_out_m: List[float]  # (K,) outer ridge height along N at u=0
    arch_edge_m: List[float]  # (K,) transverse edge curl offset along N at u=w_left/w_right
    arch_in_m: List[float]  # (K,) inner thickness along N (negative for closed tubes)
    area_cm2_est: float = 0.0
    length_mm: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "card_id": int(self.card_id),
            "tier": self.tier,
            "zone": self.zone,
            "cross_section": self.cross_section,
            "centers_m": [[round(float(x), 5) for x in p] for p in self.centers_m],
            "normals": [[round(float(x), 4) for x in n] for n in self.normals],
            "w_left_m": [round(float(v), 5) for v in self.w_left_m],
            "w_right_m": [round(float(v), 5) for v in self.w_right_m],
            "arch_out_m": [round(float(v), 5) for v in self.arch_out_m],
            "arch_edge_m": [round(float(v), 5) for v in self.arch_edge_m],
            "arch_in_m": [round(float(v), 5) for v in self.arch_in_m],
            "area_cm2_est": round(float(self.area_cm2_est), 2),
            "length_mm": round(float(self.length_mm), 1),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HairCardToken":
        return cls(
            card_id=int(d["card_id"]),
            tier=str(d["tier"]),
            zone=str(d["zone"]),
            cross_section=str(d["cross_section"]),
            centers_m=d["centers_m"],
            normals=d["normals"],
            w_left_m=d["w_left_m"],
            w_right_m=d["w_right_m"],
            arch_out_m=d["arch_out_m"],
            arch_edge_m=d["arch_edge_m"],
            arch_in_m=d["arch_in_m"],
            area_cm2_est=float(d.get("area_cm2_est", 0.0)),
            length_mm=float(d.get("length_mm", 0.0)),
        )


@dataclass
class HairstyleIR:
    """Full head-removed hairstyle encoded strictly as a set of HairCardToken primitives."""

    character_id: str
    head_center_m: List[float]
    skull_radii_m: List[float]
    n_control_pts: int
    source_mode: str  # "vrm_tokenizer" | "mvdn_image_only_rlvr_v2"
    cards: List[HairCardToken] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "character_id": self.character_id,
            "head_center_m": [round(float(x), 5) for x in self.head_center_m],
            "skull_radii_m": [round(float(x), 5) for x in self.skull_radii_m],
            "n_control_pts": int(self.n_control_pts),
            "source_mode": self.source_mode,
            "n_cards": len(self.cards),
            "cards": [c.to_dict() for c in self.cards],
        }


# ---------------------------------------------------------------------------
# 2. Helper Geometry: Geodesic Parameterization & Zone Classifier
# ---------------------------------------------------------------------------
def classify_card_zone(
    centers: np.ndarray, head_center: np.ndarray, skull_radii: np.ndarray
) -> str:
    """Classify a hair card into anatomical zones relative to the skull frame (-Y front, +Z up)."""
    hc = np.asarray(head_center, dtype=np.float64)
    rx, ry, rz = [max(float(r), 0.04) for r in skull_radii]
    rel = centers - hc[None, :]
    mid = rel[len(rel) // 2]
    tip = rel[-1]
    r_tip = math.hypot(tip[0] / rx, tip[1] / ry)
    if (tip[2] < -2.2 * rz) or (r_tip > 1.75):
        return "appendage"
    if mid[1] < -0.25 * ry and abs(mid[0]) < 1.05 * rx:
        return "bangs"
    if mid[2] > 0.65 * rz and abs(mid[1]) < 0.75 * ry:
        return "crown"
    if abs(mid[0]) >= 0.75 * rx and mid[1] < 0.45 * ry:
        return "side"
    return "back"


def _smooth_frame_sequence(
    centers: np.ndarray, raw_normals: np.ndarray, head_center: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute continuous orthonormal (T, N, B) Frenet/Bishop frames along K centerline stations."""
    K = len(centers)
    T = np.zeros((K, 3), dtype=np.float64)
    if K >= 2:
        T[0] = centers[1] - centers[0]
        T[-1] = centers[-1] - centers[-2]
        if K > 2:
            T[1:-1] = centers[2:] - centers[:-2]
    else:
        T[0] = np.array([0.0, 0.0, -1.0])
    t_len = np.linalg.norm(T, axis=1)
    for k in range(K):
        if t_len[k] > 1e-7:
            T[k] /= t_len[k]
        elif k > 0:
            T[k] = T[k - 1]
        else:
            T[k] = np.array([0.0, 0.0, -1.0])

    N = np.zeros((K, 3), dtype=np.float64)
    B = np.zeros((K, 3), dtype=np.float64)
    for k in range(K):
        n = raw_normals[k].copy()
        n = n - np.dot(n, T[k]) * T[k]
        nl = np.linalg.norm(n)
        if nl < 1e-5:
            # Fallback: radial outward from head center
            rad = centers[k] - head_center
            n = rad - np.dot(rad, T[k]) * T[k]
            nl = np.linalg.norm(n)
        if nl < 1e-5:
            ref = np.array([0.0, -1.0, 0.0]) if abs(T[k, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            n = ref - np.dot(ref, T[k]) * T[k]
            nl = np.linalg.norm(n)
        n /= max(nl, 1e-9)
        if k > 0 and np.dot(n, N[k - 1]) < 0.0:
            n = -n
        N[k] = n
        b = np.cross(T[k], N[k])
        bl = np.linalg.norm(b)
        if bl < 1e-6:
            b = np.array([1.0, 0.0, 0.0])
        else:
            b /= bl
        B[k] = b
    return T, N, B


def fit_control_point_token_from_points(
    pts: np.ndarray,
    nrms: np.ndarray,
    s_param: np.ndarray,
    card_id: int,
    head_center: np.ndarray,
    skull_radii: np.ndarray,
    K: int = 10,
    area_cm2: float = 0.0,
    prefer_closed: Optional[bool] = None,
) -> Optional[HairCardToken]:
    """Fit a canonical K-station HairCardToken to an oriented surface point set parameterized by s in [0, 1]."""
    if len(pts) < 4:
        return None
    s = np.asarray(s_param, dtype=np.float64)
    s_min, s_max = float(np.min(s)), float(np.max(s))
    if s_max - s_min < 1e-6:
        return None
    s = (s - s_min) / (s_max - s_min)

    stations = np.linspace(0.0, 1.0, K)
    half_win = max(0.75 / max(K - 1, 1), 0.08)

    centers = np.zeros((K, 3), dtype=np.float64)
    raw_n = np.zeros((K, 3), dtype=np.float64)
    slice_indices: List[np.ndarray] = []

    for k, sk in enumerate(stations):
        dist_s = np.abs(s - sk)
        mask = dist_s <= half_win
        if int(np.sum(mask)) < 3:
            # Take 4 nearest vertices along s
            idx = np.argsort(dist_s)[: min(5, len(pts))]
        else:
            idx = np.where(mask)[0]
        slice_indices.append(idx)
        d_local = dist_s[idx]
        d_shift = d_local - float(np.min(d_local))
        sigma = max(half_win * 0.65, 1e-4)
        w = np.exp(-0.5 * (d_shift / sigma) ** 2)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12 or not np.isfinite(w_sum):
            w = np.full(len(idx), 1.0 / len(idx), dtype=np.float64)
        else:
            w /= w_sum
        c_k = np.sum(pts[idx] * w[:, None], axis=0)
        centers[k] = c_k

        # Outward surface normal at station k (guard against closed-tube normal cancellation!)
        n_avg = np.sum(nrms[idx] * w[:, None], axis=0)
        rad = c_k - head_center
        rad_len = np.linalg.norm(rad)
        rad_u = rad / max(rad_len, 1e-6)
        if np.linalg.norm(n_avg) < 0.35:
            # Closed tube where front & back faces cancel -> pick outer-facing subset normal!
            out_dots = nrms[idx] @ rad_u
            outer_m = out_dots > 0.1
            if np.any(outer_m):
                n_avg = np.mean(nrms[idx[outer_m]], axis=0)
            else:
                n_avg = rad_u
        if np.linalg.norm(n_avg) < 1e-6:
            n_avg = rad_u
        raw_n[k] = n_avg / max(np.linalg.norm(n_avg), 1e-9)

    # Lightly smooth interior centerline stations to eliminate discretization kinks while pinning endpoints
    if K >= 5:
        c_sm = centers.copy()
        c_sm[1:-1] = 0.2 * centers[:-2] + 0.6 * centers[1:-1] + 0.2 * centers[2:]
        centers = c_sm

    # Ensure globally consistent outward normal orientation relative to skull center
    mean_dot = float(np.mean(np.sum(raw_n * (centers - head_center[None, :]), axis=1)))
    if mean_dot < 0.0:
        raw_n = -raw_n

    T, N, B = _smooth_frame_sequence(centers, raw_n, head_center)

    w_left = np.zeros(K, dtype=np.float64)
    w_right = np.zeros(K, dtype=np.float64)
    arch_out = np.zeros(K, dtype=np.float64)
    arch_edge = np.zeros(K, dtype=np.float64)
    arch_in = np.zeros(K, dtype=np.float64)

    for k in range(K):
        idx = slice_indices[k]
        rel = pts[idx] - centers[k][None, :]
        u = rel @ B[k]
        w = rel @ N[k]
        wl = float(np.percentile(u, 4.0)) if len(u) >= 6 else float(np.min(u))
        wr = float(np.percentile(u, 96.0)) if len(u) >= 6 else float(np.max(u))
        # Ensure non-zero physical width except at sharp tips
        if k == K - 1:
            wl = min(wl, -0.0004)
            wr = max(wr, 0.0004)
        else:
            wl = min(wl, -0.0012)
            wr = max(wr, 0.0012)
        # Clamp extreme outliers
        wl = max(wl, -0.048)
        wr = min(wr, 0.048)
        w_left[k] = wl
        w_right[k] = wr

        span = max(wr - wl, 1e-4)
        center_mask = np.abs(u - 0.5 * (wl + wr)) <= 0.35 * span
        edge_mask = ~center_mask

        ao = float(np.percentile(w[center_mask], 90.0)) if np.any(center_mask) else float(np.max(w))
        ai = float(np.percentile(w[center_mask], 10.0)) if np.any(center_mask) else float(np.min(w))
        ae = float(np.median(w[edge_mask])) if np.any(edge_mask) else 0.0

        arch_out[k] = float(np.clip(ao, -0.015, 0.025))
        arch_edge[k] = float(np.clip(ae, -0.025, 0.015))
        arch_in[k] = float(np.clip(ai, -0.025, 0.010))

    # Decide closed diamond vs open curved ribbon from measured inner thickness vs width
    med_thick = float(np.median(arch_out - arch_in))
    med_width = float(np.median(w_right - w_left))
    if prefer_closed is not None:
        is_closed = prefer_closed
    else:
        # True closed prism/diamond lock has substantial inner depth behind the edge plane
        is_closed = bool((med_thick > 0.0045) and (float(np.median(arch_edge - arch_in)) > 0.0022))

    # Re-center centerline offset along B so w_left/w_right stay balanced and clean
    u_mid = 0.5 * (w_left + w_right)
    centers = centers + u_mid[:, None] * B
    w_left = w_left - u_mid
    w_right = w_right - u_mid

    seg_lens = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    total_len_m = float(np.sum(seg_lens))
    if total_len_m < 0.006:
        return None

    # Estimate surface area if not passed
    if area_cm2 <= 0.0:
        perim = (w_right - w_left) * (2.0 if is_closed else 1.15)
        area_cm2 = float(np.sum(0.5 * (perim[:-1] + perim[1:]) * seg_lens) * 1e4)

    if area_cm2 >= 40.0:
        tier = "macro"
    elif area_cm2 >= 10.0:
        tier = "medium"
    else:
        tier = "fine"
    zone = classify_card_zone(centers, head_center, skull_radii)

    return HairCardToken(
        card_id=card_id,
        tier=tier,
        zone=zone,
        cross_section="closed_diamond" if is_closed else "curved_ribbon",
        centers_m=centers.tolist(),
        normals=N.tolist(),
        w_left_m=w_left.tolist(),
        w_right_m=w_right.tolist(),
        arch_out_m=arch_out.tolist(),
        arch_edge_m=arch_edge.tolist(),
        arch_in_m=arch_in.tolist(),
        area_cm2_est=area_cm2,
        length_mm=total_len_m * 1000.0,
    )


# ---------------------------------------------------------------------------
# 3. VRM Mesh -> HairstyleIR Tokenizer (Data RSI Artist Demonstration Extractor)
# ---------------------------------------------------------------------------
def tokenize_hair_mesh_to_ir(
    V: np.ndarray,
    F: np.ndarray,
    character_id: str,
    head_center: np.ndarray,
    skull_radii: np.ndarray,
    K: int = 10,
    weld_tol_m: float = 1e-4,
    max_single_card_width_m: float = 0.055,
) -> HairstyleIR:
    """Convert any real VRM hair mesh into compact invertible HairCardToken sequences.

    Handles:
      - UV-seam welding (0.1 mm)
      - Filtering isolated rigging/floor stray artifacts (e.g. z < head_z - 0.90 m)
      - Geodesic root-to-tip parameterization (works on curls, braids, ponytails)
      - Automatic transverse sub-slicing of wide fused back curtains into individual ribbon tokens
    """
    hc = np.asarray(head_center, dtype=np.float64)
    sr = np.asarray(skull_radii, dtype=np.float64)

    # 1. Weld coincident vertices
    q = np.round(V / weld_tol_m).astype(np.int64)
    _, uniq_idx, inv_v = np.unique(q, axis=0, return_index=True, return_inverse=True)
    Vw = V[uniq_idx]
    Fw = inv_v[F].astype(np.int32)

    # Filter degenerate faces & stray floor rigging triangles (> 0.90 m below head center)
    v0, v1, v2 = Vw[Fw[:, 0]], Vw[Fw[:, 1]], Vw[Fw[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    tri_cz = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    valid = (tri_areas > 1e-10) & (tri_cz > hc[2] - 0.90)
    Fw = Fw[valid]
    tri_areas = tri_areas[valid]
    vn_all = compute_vertex_normals(Vw, Fw)

    # 2. Connected components (individual hair cards)
    n_v = len(Vw)
    rows = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2], Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    cols = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0], Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_comp, v_labels = connected_components(adj, directed=False)
    f_labels = v_labels[Fw[:, 0]]
    comp_areas = np.bincount(f_labels, weights=tri_areas, minlength=n_comp)
    order = np.argsort(-comp_areas)

    tokens: List[HairCardToken] = []
    next_id = 1

    for comp_id in order:
        fm = f_labels == comp_id
        nt = int(np.sum(fm))
        area_cm2 = float(comp_areas[comp_id] * 1e4)
        if nt < 2 or area_cm2 < 0.25:
            continue

        fc = Fw[fm]
        u_verts, inv_c = np.unique(fc, return_inverse=True)
        Vc = Vw[u_verts]
        Nc = vn_all[u_verts]
        Fc = inv_c.reshape(-1, 3)
        nv = len(Vc)
        if nv < 4:
            continue

        # Build edge-length weighted graph for exact geodesic parameterization
        e01 = Fc[:, [0, 1]]
        e12 = Fc[:, [1, 2]]
        e20 = Fc[:, [2, 0]]
        edges = np.vstack([e01, e12, e20])
        edges = np.vstack([edges, edges[:, [1, 0]]])
        elen = np.linalg.norm(Vc[edges[:, 0]] - Vc[edges[:, 1]], axis=1) + 1e-7
        G = csr_matrix((elen, (edges[:, 0], edges[:, 1])), shape=(nv, nv))

        # 2-pass geodesic diameter -> root (closer to crown / higher z) & tip
        crown_pt = hc + np.array([0.0, 0.0, 0.85 * sr[2]])
        v_start = int(np.argmin(np.linalg.norm(Vc - crown_pt[None, :], axis=1)))
        d0 = dijkstra(G, directed=False, indices=v_start)
        d0 = np.where(np.isfinite(d0), d0, 0.0)
        v_a = int(np.argmax(d0))
        da = dijkstra(G, directed=False, indices=v_a)
        da = np.where(np.isfinite(da), da, 0.0)
        v_b = int(np.argmax(da))

        # Pick root as the endpoint higher in Z (or closer to crown if Z within 2 cm)
        if abs(Vc[v_a, 2] - Vc[v_b, 2]) > 0.02:
            v_root, v_tip = (v_a, v_b) if Vc[v_a, 2] >= Vc[v_b, 2] else (v_b, v_a)
        else:
            da_c = float(np.linalg.norm(Vc[v_a] - crown_pt))
            db_c = float(np.linalg.norm(Vc[v_b] - crown_pt))
            v_root, v_tip = (v_a, v_b) if da_c <= db_c else (v_b, v_a)

        dr = dijkstra(G, directed=False, indices=v_root)
        dt = dijkstra(G, directed=False, indices=v_tip)
        dr = np.where(np.isfinite(dr), dr, 0.0)
        dt = np.where(np.isfinite(dt), dt, 0.0)
        s_geo = dr / np.maximum(dr + dt, 1e-8)

        # Check transverse width to detect fused wide sheets / back curtains
        ctr = Vc - Vc.mean(axis=0)
        evals, evecs = np.linalg.eigh((ctr.T @ ctr) / nv)
        s1, s2 = math.sqrt(max(evals[-1], 1e-12)), math.sqrt(max(evals[-2], 1e-12))
        approx_w = 2.0 * math.sqrt(3.0) * s2
        aspect = s1 / max(s2, 1e-5)

        if (approx_w > max_single_card_width_m and area_cm2 > 75.0) or (area_cm2 > 260.0 and aspect < 2.2):
            # Wide fused hair sheet (e.g. back curtain or wide crown shell):
            # Sub-slice cleanly along unwrapped azimuth around head_center (or secondary PCA axis)
            rel_xy = Vc[:, :2] - hc[:2][None, :]
            ang = np.arctan2(rel_xy[:, 0], rel_xy[:, 1])  # 0 = back (+Y), +/-pi = front (-Y)
            # Check if sheet wraps near +/-pi (front); unwrap around circular mean
            mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
            d_ang = np.arctan2(np.sin(ang - mean_ang), np.cos(ang - mean_ang))
            ang_span = float(np.percentile(d_ang, 98.0) - np.percentile(d_ang, 2.0))

            # Use z-coordinate for longitudinal flow on vertical curtains!
            z_span = float(Vc[:, 2].max() - Vc[:, 2].min())
            if ang_span > 0.45 and z_span > 0.06:
                u_split = d_ang
                s_long = (Vc[:, 2].max() - Vc[:, 2]) / max(z_span, 1e-5)
                n_strips = int(np.clip(round(ang_span / 0.24), 3, 12))
            else:
                # Planar wide accessory/card: split along 2nd PCA axis
                u_split = ctr @ evecs[:, -2]
                s_long = s_geo
                n_strips = int(np.clip(round(approx_w / 0.030), 2, 8))

            edges_u = np.linspace(float(u_split.min()), float(u_split.max()), n_strips + 1)
            du = (edges_u[1] - edges_u[0]) * 0.14  # 14% overlap so adjacent strips seal cleanly
            for si in range(n_strips):
                sm = (u_split >= edges_u[si] - du) & (u_split <= edges_u[si + 1] + du)
                if int(np.sum(sm)) < 6:
                    continue
                tok = fit_control_point_token_from_points(
                    Vc[sm],
                    Nc[sm],
                    s_long[sm],
                    card_id=next_id,
                    head_center=hc,
                    skull_radii=sr,
                    K=K,
                    area_cm2=area_cm2 / n_strips,
                )
                if tok is not None:
                    tokens.append(tok)
                    next_id += 1
        else:
            # Standard single hair lock -> single HairCardToken
            tok = fit_control_point_token_from_points(
                Vc,
                Nc,
                s_geo,
                card_id=next_id,
                head_center=hc,
                skull_radii=sr,
                K=K,
                area_cm2=area_cm2,
            )
            if tok is not None:
                tokens.append(tok)
                next_id += 1

    return HairstyleIR(
        character_id=character_id,
        head_center_m=hc.tolist(),
        skull_radii_m=sr.tolist(),
        n_control_pts=K,
        source_mode="vrm_tokenizer",
        cards=tokens,
    )


# ---------------------------------------------------------------------------
# 4. Pure Parametric Decoder: HairstyleIR -> Clean Manifold MeshParts
# ---------------------------------------------------------------------------
def decode_card_token_to_mesh(
    tok: HairCardToken, head_center: np.ndarray, n_subdiv_len: int = 14
) -> Optional[MeshPart]:
    """Decode a single HairCardToken into a smooth, clean manifold MeshPart (zero GT verts!)."""
    C_ctrl = np.asarray(tok.centers_m, dtype=np.float64)
    N_ctrl = np.asarray(tok.normals, dtype=np.float64)
    wl_ctrl = np.asarray(tok.w_left_m, dtype=np.float64)
    wr_ctrl = np.asarray(tok.w_right_m, dtype=np.float64)
    ao_ctrl = np.asarray(tok.arch_out_m, dtype=np.float64)
    ae_ctrl = np.asarray(tok.arch_edge_m, dtype=np.float64)
    ai_ctrl = np.asarray(tok.arch_in_m, dtype=np.float64)

    K = len(C_ctrl)
    if K < 3:
        return None
    s_in = np.linspace(0.0, 1.0, K)
    s_out = np.linspace(0.0, 1.0, n_subdiv_len)

    # Shape-preserving PCHIP interpolation along card length (zero spline overshoot/ringing)
    C = PchipInterpolator(s_in, C_ctrl, axis=0)(s_out)
    N_raw = PchipInterpolator(s_in, N_ctrl, axis=0)(s_out)
    wl = PchipInterpolator(s_in, wl_ctrl)(s_out)
    wr = PchipInterpolator(s_in, wr_ctrl)(s_out)
    ao = PchipInterpolator(s_in, ao_ctrl)(s_out)
    ae = PchipInterpolator(s_in, ae_ctrl)(s_out)
    ai = PchipInterpolator(s_in, ai_ctrl)(s_out)

    # Enforce safe physical width & tip taper
    wl = np.minimum(wl, -0.0005)
    wr = np.maximum(wr, 0.0005)
    T, N, B = _smooth_frame_sequence(C, N_raw, np.asarray(head_center, dtype=np.float64))

    S = n_subdiv_len
    if tok.cross_section == "closed_diamond":
        # 4-vertex closed diamond ring: [0=left, 1=outer_ridge, 2=right, 3=inner_back]
        # Guarantee strictly positive cross-section height to avoid degenerate faces
        ao_s = np.maximum(ao, ae + 0.0012)
        ai_s = np.minimum(ai, ae - 0.0012)
        # Smooth pinch at exact tip/root
        ring_scale = np.ones(S, dtype=np.float64)
        ring_scale[0] = 0.35
        ring_scale[-1] = 0.15

        verts = np.zeros((S * 4, 3), dtype=np.float64)
        for i in range(S):
            sc = ring_scale[i]
            c = C[i]
            b = B[i]
            n = N[i]
            verts[i * 4 + 0] = c + (wl[i] * sc) * b + (ae[i] * sc) * n
            verts[i * 4 + 1] = c + (ao_s[i] * sc) * n
            verts[i * 4 + 2] = c + (wr[i] * sc) * b + (ae[i] * sc) * n
            verts[i * 4 + 3] = c + (ai_s[i] * sc) * n

        faces: List[List[int]] = []
        for i in range(S - 1):
            r0 = i * 4
            r1 = (i + 1) * 4
            for j in range(4):
                jn = (j + 1) % 4
                faces.append([r0 + j, r1 + j, r1 + jn])
                faces.append([r0 + j, r1 + jn, r0 + jn])
        # Root & tip caps
        faces.append([0, 2, 1])
        faces.append([0, 3, 2])
        rt = (S - 1) * 4
        faces.append([rt + 0, rt + 1, rt + 2])
        faces.append([rt + 0, rt + 2, rt + 3])
    else:
        # 5-vertex smooth arched-V anime ribbon: [0=left, 1=mid-left, 2=ridge, 3=mid-right, 4=right]
        ring_scale = np.ones(S, dtype=np.float64)
        ring_scale[-1] = 0.15
        verts = np.zeros((S * 5, 3), dtype=np.float64)
        for i in range(S):
            sc = ring_scale[i]
            c = C[i]
            b = B[i]
            n = N[i]
            # Smooth quadratic arch between edge height ae[i] and center ridge ao[i]
            w_mid = 0.72 * ao[i] + 0.28 * ae[i]
            verts[i * 5 + 0] = c + (wl[i] * sc) * b + (ae[i] * sc) * n
            verts[i * 5 + 1] = c + (0.5 * wl[i] * sc) * b + (w_mid * sc) * n
            verts[i * 5 + 2] = c + (ao[i] * sc) * n
            verts[i * 5 + 3] = c + (0.5 * wr[i] * sc) * b + (w_mid * sc) * n
            verts[i * 5 + 4] = c + (wr[i] * sc) * b + (ae[i] * sc) * n

        faces = []
        for i in range(S - 1):
            r0 = i * 5
            r1 = (i + 1) * 5
            for j in range(4):
                faces.append([r0 + j, r1 + j, r1 + j + 1])
                faces.append([r0 + j, r1 + j + 1, r0 + j + 1])

    F_arr = np.asarray(faces, dtype=np.int32)
    # Remove any accidental near-zero-area triangles
    v0, v1, v2 = verts[F_arr[:, 0]], verts[F_arr[:, 1]], verts[F_arr[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    F_arr = F_arr[areas > 1e-11]
    if len(F_arr) == 0:
        return None

    return MeshPart(
        name=f"card_{tok.card_id:03d}_{tok.zone}_{tok.tier}",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=verts,
        faces=F_arr,
        normals=compute_vertex_normals(verts, F_arr),
        region_ids=np.full(len(F_arr), tok.card_id, dtype=np.int32),
        color_rgb=(120, 120, 120),
    )


def decode_ir_to_parts(ir: HairstyleIR, n_subdiv_len: int = 14) -> List[MeshPart]:
    """Decode an entire HairstyleIR into clean MeshParts."""
    hc = np.asarray(ir.head_center_m, dtype=np.float64)
    parts: List[MeshPart] = []
    for tok in ir.cards:
        p = decode_card_token_to_mesh(tok, hc, n_subdiv_len=n_subdiv_len)
        if p is not None:
            parts.append(p)
    return parts


# ---------------------------------------------------------------------------
# 5. Blender Headless `bpy` Curve + Bevel + @kensyouen_Y NPR Normal Transfer Exporter
# ---------------------------------------------------------------------------
def export_ir_to_blender_script(ir_json_path: Path, out_script_path: Path) -> None:
    """Write a standalone Blender 3.6+/4.x headless script to import HairstyleIR as Curve+Bevel hair cards."""
    script = f'''#!/usr/bin/env python3
"""Headless Blender Curve-to-Hair-Card + @kensyouen_Y NPR Custom-Normal Transfer Script.

Usage:
    blender --background --python {out_script_path.name} -- \\
        --ir_json {ir_json_path.name} --out_blend hair_cards.blend --out_glb hair_cards.glb
"""
import argparse
import json
import math
import sys
import bpy
from mathutils import Vector


def build_bevel_profile(name="HairCard_ArchedV_Bevel", closed=False):
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "2D"
    sp = curve_data.splines.new("POLY")
    if closed:
        pts = [(-1.0, 0.0, 0.0, 1.0), (0.0, 0.32, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0), (0.0, -0.25, 0.0, 1.0)]
        sp.use_cyclic_u = True
    else:
        pts = [(-1.0, -0.08, 0.0, 1.0), (-0.5, 0.16, 0.0, 1.0), (0.0, 0.28, 0.0, 1.0), (0.5, 0.16, 0.0, 1.0), (1.0, -0.08, 0.0, 1.0)]
        sp.use_cyclic_u = False
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = p
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    return obj


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir_json", required=True)
    ap.add_argument("--out_blend", default="hair_cards.blend")
    ap.add_argument("--out_glb", default="hair_cards.glb")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ir = json.loads(open(args.ir_json, "r", encoding="utf-8").read())
    hc = Vector(ir["head_center_m"])
    sr = ir["skull_radii_m"]

    bev_open = build_bevel_profile("Bevel_OpenRibbon", closed=False)
    bev_closed = build_bevel_profile("Bevel_ClosedDiamond", closed=True)

    # Smooth ellipsoid proxy for @kensyouen_Y NPR outer normal transfer
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1.0, location=hc)
    proxy = bpy.context.active_object
    proxy.name = "NPR_Normal_Transfer_Proxy"
    proxy.scale = (sr[0] * 1.18, sr[1] * 1.18, sr[2] * 1.18)
    bpy.ops.object.shade_smooth()
    proxy.hide_render = True

    created_objs = []
    for card in ir["cards"]:
        cid = card["card_id"]
        cd = bpy.data.curves.new(f"HairCard_{{cid:03d}}", type="CURVE")
        cd.dimensions = "3D"
        cd.resolution_u = 6
        cd.bevel_mode = "OBJECT"
        cd.bevel_object = bev_closed if card["cross_section"] == "closed_diamond" else bev_open
        cd.use_fill_caps = (card["cross_section"] == "closed_diamond")

        sp = cd.splines.new("NURBS")
        centers = card["centers_m"]
        wl = card["w_left_m"]
        wr = card["w_right_m"]
        sp.points.add(len(centers) - 1)
        for i, c in enumerate(centers):
            sp.points[i].co = (c[0], c[1], c[2], 1.0)
            half_w = max(0.001, 0.5 * (wr[i] - wl[i]))
            sp.points[i].radius = half_w
        sp.use_endpoint_u = True

        obj = bpy.data.objects.new(f"HairCard_{{cid:03d}}_{{card['zone']}}_{{card['tier']}}", cd)
        bpy.context.collection.objects.link(obj)
        created_objs.append(obj)

    # Convert curves to meshes and transfer smooth NPR custom normals (blended 35% per SiroinoSotai prior)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in created_objs:
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        mod = obj.modifiers.new("NPR_DataTransfer", type="DATA_TRANSFER")
        mod.object = proxy
        mod.use_loop_data = True
        mod.data_types_loops = {{"CUSTOM_NORMAL"}}
        mod.loop_mapping = "POLYINTERP_NEAREST"
        mod.mix_factor = 0.35
        bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    bpy.data.objects.remove(proxy, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=args.out_blend)
    bpy.ops.export_scene.gltf(filepath=args.out_glb, export_format="GLB")
    print(f"Exported {{len(created_objs)}} Blender Curve+Bevel hair cards -> {{args.out_glb}}")


if __name__ == "__main__":
    main()
'''
    out_script_path.parent.mkdir(parents=True, exist_ok=True)
    out_script_path.write_text(script, encoding="utf-8")
