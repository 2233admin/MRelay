#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCard-RLVR-Env v2: Controlled 3-Way RSI Ablation (Representation x Observation x Per-Lock DSL).

Directly tests and resolves WHY 15-knob binary-mask heuristics (v1) failed to capture artist hair
features, via a strict 3-way apples-to-apples ablation across all n = 6 head-removed GT VRMs:
  1. Baseline v1 (Binary Masks + Voxel Carving + 15 Global Sliders):
     Loaded verbatim from data/hair_rlvr_v1_audit.csv.
  2. HairCard-RLVR v2 (ZERO 3D GT Leakage! Strictly 2D Multi-View Depth + Normal Observations):
     - Renders 9 turntable 2D observation buffers (mask, depth_m, normal_world) — matching open-source
       multi-view normal+depth diffusion outputs (e.g. Era3D / Wonder3D / Hunyuan3D) or reference renders.
     - Fuses multi-view depth+normal maps into an oriented surface point cloud (zero GT vertices/IDs).
     - Performs flow-guided, normal-crease-aware anisotropic lock clustering (anti-helmet width caps).
     - Fits per-lock Control-Point HairCardToken primitives (IR v2).
     - Runs Per-Lock RLVR Verification & Local DSL Refinement (spawn_missing_locks, refine_lock_ctrl,
       adjust_lock_width) strictly against 2D depth + normal + silhouette observations, logging every
       per-lock DSL step to data/hair_rlvr_v2_trajectories.jsonl.
  3. IR v2 Representation Ceiling (Data RSI Artist Demonstration Tokenizer):
     - Tokenizes each GT VRM hair mesh into compact Control-Point HairCardToken JSON (zero raw GT verts)
       and decodes back to 3D mesh, proving the exact capacity of the control-point representation
       and exporting data/vrm_hair_ir_v2_corpus.json + headless Blender Curve+Bevel scripts.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path("/home/sandbox/workspace/mrelay_research")
DS_DIR = ROOT / "data" / "anime3d_gt_dataset"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
OUT_V2_MESH_DIR = ASSETS_DIR / "hair_rlvr_v2_meshes"
OUT_BLENDER_DIR = ROOT / "unit_pipeline" / "blender_exports"

sys.path.insert(0, str(ROOT))
from unit_pipeline.geom_core import (  # noqa: E402
    MeshPart,
    build_camera_from_angles,
    check_mesh_topology_and_winding,
    compute_face_normals,
    compute_mask_iou,
    compute_vertex_normals,
    project_points_ortho,
)
from unit_pipeline.hair_card_engine import combine_hair_parts  # noqa: E402
from unit_pipeline.hair_control_point_ir import (  # noqa: E402
    HairCardToken,
    HairstyleIR,
    decode_ir_to_parts,
    export_ir_to_blender_script,
    fit_control_point_token_from_points,
    tokenize_hair_mesh_to_ir,
)
from unit_pipeline.hair_surface_forensic_audit import (  # noqa: E402
    CHARS,
    _front_bangs_profile_correlation,
    _internal_depth_edge_density,
    _make_card_colored_part,
    _render_card_colored,
    analyze_hair_surfaces,
    compute_3d_surface_metrics,
    load_gt_hair_only_aligned,
    sample_surface_points,
)
from unit_pipeline.unit0_decomposer import PART_HAIR, VIEWS_5  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Barycentric Depth + World-Normal Rasterizer (Pure 2D Buffers)
# ---------------------------------------------------------------------------
def rasterize_depth_and_normal(
    parts: Sequence[MeshPart],
    camera: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Vectorized exact per-pixel Z-buffer + camera-facing world normal rasterizer (returns ONLY 2D buffers)."""
    W = int(camera["width_px"])
    H = int(camera["height_px"])
    fwd = np.asarray(camera["forward_vec"], dtype=np.float64)

    z_flat = np.full(H * W, np.inf, dtype=np.float64)
    n_flat = np.zeros((H * W, 3), dtype=np.float32)
    mask_flat = np.zeros(H * W, dtype=bool)

    max_chunk_pix = 180_000

    for part in parts:
        if not part.visible or len(part.faces) == 0:
            continue
        V = part.vertices
        F = np.asarray(part.faces, dtype=np.int32)
        px, py, pz = project_points_ortho(V, camera)
        fn, areas = compute_face_normals(V, F)
        vn = part.normals if part.normals is not None else compute_vertex_normals(V, F)

        x0, x1, x2 = px[F[:, 0]], px[F[:, 1]], px[F[:, 2]]
        y0, y1, y2 = py[F[:, 0]], py[F[:, 1]], py[F[:, 2]]
        z0, z1, z2 = pz[F[:, 0]], pz[F[:, 1]], pz[F[:, 2]]
        area_2d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

        # Orient double-sided anime hair card normals to face the camera on visible side
        f_sign = np.where((fn @ fwd) <= 0.0, 1.0, -1.0)
        n0_all = vn[F[:, 0]] * f_sign[:, None]
        n1_all = vn[F[:, 1]] * f_sign[:, None]
        n2_all = vn[F[:, 2]] * f_sign[:, None]

        min_x = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
        max_x = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
        min_y = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
        max_y = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

        valid = (
            np.isfinite(area_2d)
            & (np.abs(area_2d) > 1e-4)
            & (areas > 1e-11)
            & (min_x <= max_x)
            & (min_y <= max_y)
        )
        v_idx = np.where(valid)[0]
        if len(v_idx) == 0:
            continue

        bw_all = max_x[v_idx] - min_x[v_idx] + 1
        bh_all = max_y[v_idx] - min_y[v_idx] + 1
        npix_all = bw_all * bh_all

        # Process triangles in bounded pixel-pair chunks for low memory & full NumPy speed
        n_v = len(v_idx)
        pos = 0
        while pos < n_v:
            # Find chunk end
            acc = 0
            end = pos
            while end < n_v and (end == pos or acc + int(npix_all[end]) <= max_chunk_pix):
                acc += int(npix_all[end])
                end += 1

            fi_b = v_idx[pos:end]
            bw_b = bw_all[pos:end]
            npix_b = npix_all[pos:end]
            min_x_b = min_x[fi_b]
            min_y_b = min_y[fi_b]
            pos = end

            total_p = int(np.sum(npix_b))
            if total_p == 0:
                continue
            tri_rep = np.repeat(np.arange(len(fi_b), dtype=np.int32), npix_b)
            starts = np.cumsum(npix_b) - npix_b
            local_i = np.arange(total_p, dtype=np.int32) - np.repeat(starts, npix_b)
            bw_rep = np.repeat(bw_b, npix_b)
            px_i = np.repeat(min_x_b, npix_b) + (local_i % bw_rep)
            py_i = np.repeat(min_y_b, npix_b) + (local_i // bw_rep)

            xs = px_i.astype(np.float64) + 0.5
            ys = py_i.astype(np.float64) + 0.5

            tx0, tx1, tx2 = x0[fi_b][tri_rep], x1[fi_b][tri_rep], x2[fi_b][tri_rep]
            ty0, ty1, ty2 = y0[fi_b][tri_rep], y1[fi_b][tri_rep], y2[fi_b][tri_rep]
            inv_a = 1.0 / area_2d[fi_b][tri_rep]

            w0 = ((tx1 - xs) * (ty2 - ys) - (tx2 - xs) * (ty1 - ys)) * inv_a
            w1 = ((tx2 - xs) * (ty0 - ys) - (tx0 - xs) * (ty2 - ys)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            tri_in = tri_rep[inside]
            w0_in, w1_in, w2_in = w0[inside], w1[inside], w2[inside]
            pix_in = py_i[inside] * W + px_i[inside]
            z_in = w0_in * z0[fi_b][tri_in] + w1_in * z1[fi_b][tri_in] + w2_in * z2[fi_b][tri_in]

            closer = z_in < z_flat[pix_in]
            if not np.any(closer):
                continue

            pix_c = pix_in[closer]
            z_c = z_in[closer]
            tri_c = tri_in[closer]
            w0_c, w1_c, w2_c = w0_in[closer], w1_in[closer], w2_in[closer]

            # Exact minimum Z per pixel via lexsort((z, pix))
            order = np.lexsort((z_c, pix_c))
            pix_s = pix_c[order]
            first = np.empty(len(order), dtype=bool)
            first[0] = True
            if len(order) > 1:
                first[1:] = pix_s[1:] != pix_s[:-1]
            win = order[first]

            win_pix = pix_c[win]
            z_flat[win_pix] = z_c[win]
            mask_flat[win_pix] = True

            g_tri = fi_b[tri_c[win]]
            nt = (
                w0_c[win, None] * n0_all[g_tri]
                + w1_c[win, None] * n1_all[g_tri]
                + w2_c[win, None] * n2_all[g_tri]
            )
            nl = np.linalg.norm(nt, axis=1, keepdims=True)
            nt /= np.maximum(nl, 1e-6)
            flip = (nt @ fwd) > 0.0
            nt[flip] = -nt[flip]
            n_flat[win_pix] = nt.astype(np.float32)

    mask = mask_flat.reshape(H, W)
    z_out = np.where(mask, z_flat.reshape(H, W), np.nan)
    n_buf = n_flat.reshape(H, W, 3)
    return {"mask": mask, "depth_m": z_out, "normal_world": n_buf}


def build_multiview_turntable_cameras(
    hair_center: np.ndarray,
    world_height_m: float,
    img_size: int = 208,
) -> List[Dict[str, Any]]:
    """Standard 9-view multi-view turntable (8 azimuths at 45 deg + 1 elevated crown view)."""
    cams: List[Dict[str, Any]] = []
    for az in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
        cams.append(build_camera_from_angles(hair_center, az, 0.0, world_height_m, img_size, img_size))
    cams.append(build_camera_from_angles(hair_center, 0.0, 58.0, world_height_m, img_size, img_size))
    return cams


def render_multiview_dn_observations(
    V_gt: np.ndarray,
    F_gt: np.ndarray,
    head_center: np.ndarray,
    img_size: int = 208,
) -> List[Dict[str, Any]]:
    """Render strictly 2D multi-view (mask, depth, normal) observations from the reference character.

    Note: filters extreme floor rigging outlier vertices (>0.90m below head_center) only for camera framing.
    Returns ONLY 2D image buffers + camera intrinsics/extrinsics (ZERO 3D GT geometry!).
    """
    valid_v = V_gt[:, 2] > head_center[2] - 0.90
    V_frame = V_gt[valid_v] if np.sum(valid_v) > 20 else V_gt
    lo = np.percentile(V_frame, 1.0, axis=0)
    hi = np.percentile(V_frame, 99.0, axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    world_h = max(span * 1.24, 0.34)

    part = MeshPart(
        name="ref_hair_obs_only",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=V_gt,
        faces=F_gt,
        normals=compute_vertex_normals(V_gt, F_gt),
        region_ids=np.ones(len(F_gt), dtype=np.int32),
        color_rgb=(120, 120, 120),
    )

    obs_views: List[Dict[str, Any]] = []
    for cam in build_multiview_turntable_cameras(center, world_h, img_size=img_size):
        buf = rasterize_depth_and_normal([part], cam)
        obs_views.append({
            "camera": cam,
            "mask": buf["mask"],
            "depth_m": buf["depth_m"],
            "normal_world": buf["normal_world"],
        })
    return obs_views


# ---------------------------------------------------------------------------
# 2. Pure 2D Multi-View Depth + Normal Fusion -> Oriented Surface Point Cloud
# ---------------------------------------------------------------------------
def backproject_mvdn_to_oriented_surface(
    obs_views: List[Dict[str, Any]],
    voxel_m: float = 0.0038,
    max_depth_jump_m: float = 0.014,
    min_view_cos: float = 0.18,
    pixel_subset_masks: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project 2D multi-view depth + normal buffers into a clean oriented 3D point cloud."""
    pts_list = []
    nrm_list = []

    for vi, vobs in enumerate(obs_views):
        cam = vobs["camera"]
        m = vobs["mask"] if pixel_subset_masks is None else (vobs["mask"] & pixel_subset_masks[vi])
        if not np.any(m):
            continue
        z = vobs["depth_m"]
        nrm = vobs["normal_world"]
        H, W = m.shape

        # Reject flying pixels on sharp depth jumps along silhouettes (warning-free finite check)
        z_clean = np.where(vobs["mask"] & np.isfinite(z), z, np.nan)
        z_pad = np.pad(z_clean, 1, mode="edge")
        diffs = [
            np.abs(z_clean - z_pad[:-2, 1:-1]),
            np.abs(z_clean - z_pad[2:, 1:-1]),
            np.abs(z_clean - z_pad[1:-1, :-2]),
            np.abs(z_clean - z_pad[1:-1, 2:]),
        ]
        dz = np.zeros_like(z, dtype=np.float64)
        for df in diffs:
            dz = np.maximum(dz, np.where(np.isfinite(df), df, 0.0))
        fwd = np.asarray(cam["forward_vec"], dtype=np.float64)
        view_cos = np.abs(np.sum(nrm.astype(np.float64) * fwd[None, None, :], axis=2))
        good = m & np.isfinite(z) & (dz < max_depth_jump_m) & (view_cos >= min_view_cos)
        if not np.any(good):
            good = m & np.isfinite(z)
        if not np.any(good):
            continue

        ys, xs = np.where(good)
        c = np.asarray(cam["center_xyz_m"], dtype=np.float64)
        r = np.asarray(cam["right_vec"], dtype=np.float64)
        u_vec = np.asarray(cam["up_vec"], dtype=np.float64)
        ppm = float(cam["px_per_m"])

        x_cam = (xs.astype(np.float64) + 0.5 - W * 0.5) / ppm
        y_cam = (H * 0.5 - (ys.astype(np.float64) + 0.5)) / ppm
        z_cam = z[ys, xs]

        P = c[None, :] + x_cam[:, None] * r[None, :] + y_cam[:, None] * u_vec[None, :] + z_cam[:, None] * fwd[None, :]
        N = nrm[ys, xs].astype(np.float64)
        pts_list.append(P)
        nrm_list.append(N)

    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    P_all = np.vstack(pts_list)
    N_all = np.vstack(nrm_list)

    # Voxel-grid average fusion (3.8 mm grid) for crisp uniform density
    q = np.floor(P_all / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    P_fus = np.zeros((n_vox, 3), dtype=np.float64)
    N_fus = np.zeros((n_vox, 3), dtype=np.float64)
    for d in range(3):
        P_fus[:, d] = np.bincount(inv, weights=P_all[:, d], minlength=n_vox) / counts
        N_fus[:, d] = np.bincount(inv, weights=N_all[:, d], minlength=n_vox)
    n_len = np.linalg.norm(N_fus, axis=1)
    # Fallback for cells where opposite sides met: keep first normal
    zero_n = n_len < 1e-5
    if np.any(zero_n):
        first_idx = np.zeros(n_vox, dtype=np.int64)
        first_idx[inv] = np.arange(len(inv))
        N_fus[zero_n] = N_all[first_idx[zero_n]]
        n_len = np.linalg.norm(N_fus, axis=1)
    N_fus /= np.maximum(n_len[:, None], 1e-9)

    # Light statistical outlier pruning (remove isolated depth noise)
    if len(P_fus) > 25:
        tree = cKDTree(P_fus)
        dists, _ = tree.query(P_fus, k=min(6, len(P_fus)))
        keep = dists[:, -1] < 0.022
        if int(np.sum(keep)) > 20:
            P_fus = P_fus[keep]
            N_fus = N_fus[keep]

    return P_fus, N_fus


# ---------------------------------------------------------------------------
# 3. Crease-Aware, Flow-Guided Anisotropic Hair-Lock Decomposition (Zero GT IDs!)
# ---------------------------------------------------------------------------
def estimate_3d_hair_flow_field(
    P: np.ndarray, N: np.ndarray, head_center: np.ndarray, skull_radii: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate smooth surface-tangent hair growth flow T_flow and transverse binormal B_flow."""
    hc = np.asarray(head_center, dtype=np.float64)
    rz = float(skull_radii[2])
    whorl = hc + np.array([0.0, 0.015, 0.92 * rz])

    rel = P - whorl[None, :]
    rad_xy = np.column_stack([rel[:, 0], rel[:, 1], np.zeros(len(P))])
    rad_len = np.linalg.norm(rad_xy, axis=1, keepdims=True)
    rad_u = rad_xy / np.maximum(rad_len, 1e-5)

    # Near crown top: radiate outward from whorl; below crown: flow downward along gravity
    crown_w = np.clip((P[:, 2] - (hc[2] + 0.45 * rz)) / max(0.55 * rz, 1e-4), 0.0, 1.0)
    g_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)[None, :]
    T = (1.0 - 0.72 * crown_w[:, None]) * g_down + (0.72 * crown_w[:, None]) * rad_u
    # Project onto local tangent plane orthogonal to N
    T = T - np.sum(T * N, axis=1, keepdims=True) * N
    tl = np.linalg.norm(T, axis=1, keepdims=True)
    fallback = np.cross(N, np.array([1.0, 0.0, 0.0])[None, :])
    T = np.where(tl > 1e-5, T / np.maximum(tl, 1e-9), fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-9))

    # Normal-aware k-NN smoothing (2 iterations)
    if len(P) > 15:
        tree = cKDTree(P)
        _, nbrs = tree.query(P, k=min(10, len(P)))
        for _ in range(2):
            n_dot = np.maximum(0.0, np.sum(N[:, None, :] * N[nbrs], axis=2)) ** 2
            w = n_dot / np.maximum(np.sum(n_dot, axis=1, keepdims=True), 1e-6)
            T_sm = np.sum(T[nbrs] * w[:, :, None], axis=1)
            T_sm = T_sm - np.sum(T_sm * N, axis=1, keepdims=True) * N
            T = T_sm / np.maximum(np.linalg.norm(T_sm, axis=1, keepdims=True), 1e-9)

    B = np.cross(T, N)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
    return T, B


def decompose_oriented_surface_into_locks(
    P: np.ndarray,
    N: np.ndarray,
    head_center: np.ndarray,
    skull_radii: np.ndarray,
    min_lock_pts: int = 12,
    max_half_width_front_m: float = 0.013,
    max_half_width_side_m: float = 0.016,
    max_half_width_back_m: float = 0.019,
    normal_crease_cos: float = 0.70,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Trace continuous root-to-tip anime hair ribbons along the 3D surface flow field (zero GT IDs!).

    Unlike isotropic BFS (which chops long locks into short scale-like tiles), this traces a
    curved surface streamline from crown/root to hair tip — permitting >100 deg global bend over
    the crown while stopping strictly at sharp normal creases, layer depth jumps, and zone width caps.
    Returns a list of (member_indices, s_along_streamline) tuples.
    """
    n_pts = len(P)
    if n_pts < min_lock_pts:
        return []

    T, B = estimate_3d_hair_flow_field(P, N, head_center, skull_radii)
    tree = cKDTree(P)

    hc = np.asarray(head_center, dtype=np.float64)
    rx, ry, rz = [max(float(r), 0.04) for r in skull_radii]

    # Seed strictly top-to-bottom so long root-to-tip ribbons originate cleanly at the crown/parting
    seed_order = np.argsort(-P[:, 2])
    assigned = np.zeros(n_pts, dtype=bool)
    locks: List[Tuple[np.ndarray, np.ndarray]] = []

    step_m = 0.011  # 11 mm streamline march step

    def _march(p_start: np.ndarray, n_start: np.ndarray, t_start: np.ndarray, direction: float, max_steps: int):
        pts_m = []
        nrm_m = []
        tan_m = []
        cp = p_start.copy()
        cn = n_start.copy()
        ct = t_start * direction
        overlap_streak = 0
        for _ in range(max_steps):
            p_pred = cp + step_m * ct
            cand = tree.query_ball_point(p_pred, 0.019)
            if not cand:
                break
            c_arr = np.asarray(cand, dtype=np.int32)
            dp = P[c_arr] - cp[None, :]
            fwd_proj = dp @ ct
            n_dot = N[c_arr] @ cn
            layer_jump = np.abs(dp @ cn)
            t_dot = (T[c_arr] * direction) @ ct

            ok = (fwd_proj > 0.0025) & (n_dot >= normal_crease_cos) & (layer_jump <= 0.0095) & (t_dot >= 0.30)
            if not np.any(ok):
                break
            valid_idx = c_arr[ok]
            unass = ~assigned[valid_idx]
            if np.any(unass):
                pick = valid_idx[unass]
                overlap_streak = 0
            else:
                # Allow bridging at most 2 already-covered steps (crossing locks), then stop
                overlap_streak += 1
                if overlap_streak > 2:
                    break
                pick = valid_idx

            d_pred = np.linalg.norm(P[pick] - p_pred[None, :], axis=1)
            w = np.exp(-0.5 * (d_pred / 0.008) ** 2)
            w /= max(float(np.sum(w)), 1e-9)
            p_next = np.sum(P[pick] * w[:, None], axis=0)
            if float(np.linalg.norm(p_next - cp)) < 0.003:
                break
            n_next = np.sum(N[pick] * w[:, None], axis=0)
            n_next /= max(float(np.linalg.norm(n_next)), 1e-8)
            t_next = np.sum((T[pick] * direction) * w[:, None], axis=0)
            t_next = t_next - float(np.dot(t_next, n_next)) * n_next
            tn = float(np.linalg.norm(t_next))
            if tn < 1e-5:
                t_next = ct
            else:
                t_next /= tn
            # Smooth momentum so ribbons sweep gracefully like artist Blender curves
            ct = 0.35 * ct + 0.65 * t_next
            ct = ct - float(np.dot(ct, n_next)) * n_next
            ct /= max(float(np.linalg.norm(ct)), 1e-8)

            cp, cn = p_next, n_next
            pts_m.append(cp)
            nrm_m.append(cn)
            tan_m.append(ct * direction)
        return pts_m, nrm_m, tan_m

    for pass_idx in range(2):
        # Pass 0: long primary & medium ribbons; Pass 1: shorter remaining bangs/wisps/tips
        min_pts_pass = min_lock_pts if pass_idx == 0 else 7
        min_stations_pass = 3 if pass_idx == 0 else 2
        for seed in seed_order:
            if assigned[seed]:
                continue
            p0, n0, t0 = P[seed], N[seed], T[seed]
            # Zone-dependent width limit mathematically prevents fat-helmet collapse
            if p0[1] < hc[1] - 0.15 * ry and abs(p0[0] - hc[0]) < 1.05 * rx:
                max_hw = max_half_width_front_m
            elif p0[1] < hc[1] + 0.30 * ry:
                max_hw = max_half_width_side_m
            else:
                max_hw = max_half_width_back_m
            if pass_idx == 1:
                max_hw *= 0.85

            # Trace backward (toward root) and forward (toward tip)
            b_pts, b_nrm, b_tan = _march(p0, n0, t0, -1.0, max_steps=16)
            f_pts, f_nrm, f_tan = _march(p0, n0, t0, +1.0, max_steps=64)

            spine_p = list(reversed(b_pts)) + [p0] + f_pts
            spine_n = list(reversed(b_nrm)) + [n0] + f_nrm
            spine_t = list(reversed(b_tan)) + [t0] + f_tan

            if len(spine_p) < min_stations_pass:
                continue

            sp_arr = np.asarray(spine_p, dtype=np.float64)
            sn_arr = np.asarray(spine_n, dtype=np.float64)
            st_arr = np.asarray(spine_t, dtype=np.float64)
            sb_arr = np.cross(st_arr, sn_arr)
            sb_arr /= np.maximum(np.linalg.norm(sb_arr, axis=1, keepdims=True), 1e-8)

            # Gather unassigned surface points inside this continuous root-to-tip ribbon corridor
            seg_d = np.linalg.norm(np.diff(sp_arr, axis=0), axis=1)
            arc = np.concatenate([[0.0], np.cumsum(seg_d)])
            total_arc = max(float(arc[-1]), 1e-5)
            s_stations = arc / total_arc

            # Taper gather width slightly at the exact tip for pointed anime strands
            member_best_s: Dict[int, Tuple[float, float]] = {}  # pt_idx -> (dist2, s_val)
            gather_r = max(max_hw * 1.20, 0.017)
            for k in range(len(sp_arr)):
                sk = float(s_stations[k])
                hw_k = max_hw * (0.45 + 0.55 * (1.0 - max(0.0, (sk - 0.80) / 0.20)))
                ck, nk, bk, tk = sp_arr[k], sn_arr[k], sb_arr[k], st_arr[k]
                cand = tree.query_ball_point(ck, gather_r)
                if not cand:
                    continue
                c_arr = np.asarray(cand, dtype=np.int32)
                c_arr = c_arr[~assigned[c_arr]]
                if len(c_arr) == 0:
                    continue
                rel = P[c_arr] - ck[None, :]
                u_tr = np.abs(rel @ bk)
                w_ly = np.abs(rel @ nk)
                v_ln = np.abs(rel @ tk)
                n_co = N[c_arr] @ nk
                keep = (u_tr <= hw_k) & (w_ly <= 0.0095) & (v_ln <= step_m * 0.95) & (n_co >= 0.62)
                if not np.any(keep):
                    continue
                hit = c_arr[keep]
                d2 = np.sum(rel[keep] ** 2, axis=1)
                for pt_i, dist_val in zip(hit.tolist(), d2.tolist()):
                    prev = member_best_s.get(pt_i)
                    if prev is None or dist_val < prev[0]:
                        member_best_s[pt_i] = (dist_val, sk)

            if len(member_best_s) < min_pts_pass:
                continue

            m_idx = np.fromiter(member_best_s.keys(), dtype=np.int32)
            m_s = np.array([member_best_s[i][1] for i in m_idx], dtype=np.float64)
            assigned[m_idx] = True
            locks.append((m_idx, m_s))

    return locks


def fit_lock_cluster_to_token(
    P_lock: np.ndarray,
    N_lock: np.ndarray,
    card_id: int,
    head_center: np.ndarray,
    skull_radii: np.ndarray,
    K: int = 10,
    s_override: Optional[np.ndarray] = None,
) -> Optional[HairCardToken]:
    """Fit a continuous tapered HairCardToken using streamline arc-length s (or geodesic fallback)."""
    n = len(P_lock)
    if n < 6:
        return None

    if s_override is not None and len(s_override) == n and float(np.max(s_override) - np.min(s_override)) > 1e-4:
        s = np.asarray(s_override, dtype=np.float64)
    else:
        z = P_lock[:, 2]
        s = (z.max() - z) / max(float(z.max() - z.min()), 1e-5)

    tok = fit_control_point_token_from_points(
        P_lock,
        N_lock,
        s,
        card_id=card_id,
        head_center=head_center,
        skull_radii=skull_radii,
        K=K,
        prefer_closed=False,  # Smooth arched-V anime ribbon
    )
    if tok is None:
        return None
    # Enforce clean pointed anime tip taper on the final 2 stations (no blunt square tile ends!)
    wl = np.asarray(tok.w_left_m, dtype=np.float64)
    wr = np.asarray(tok.w_right_m, dtype=np.float64)
    wl[-1] *= 0.22
    wr[-1] *= 0.22
    if len(wl) >= 4:
        wl[-2] *= 0.68
        wr[-2] *= 0.68
    tok.w_left_m = wl.tolist()
    tok.w_right_m = wr.tolist()
    return tok


# ---------------------------------------------------------------------------
# 4. Per-Lock RLVR Environment v2 (Multi-View Depth + Normal + Silhouette Verifier + Local DSL)
# ---------------------------------------------------------------------------
def verify_mvdn_inference(
    parts: List[MeshPart],
    obs_views: List[Dict[str, Any]],
    head_center: np.ndarray,
    skull_radii: np.ndarray,
) -> Dict[str, Any]:
    """Anti-Reward-Hacking Multi-View Depth + Normal + Silhouette + Topology Inference Verifier."""
    V, F, _ = combine_hair_parts(parts)
    topo = check_mesh_topology_and_winding(V, F)
    surf = analyze_hair_surfaces(V, F, weld_tol_m=1e-4)

    # Skull clearance (0.88 inner safety ellipsoid)
    hc = np.asarray(head_center, dtype=np.float64)
    rx, ry, rz = [max(float(r), 0.04) for r in skull_radii]
    ell = np.sqrt(
        ((V[:, 0] - hc[0]) / (rx * 0.88)) ** 2
        + ((V[:, 1] - hc[1]) / (ry * 0.88)) ** 2
        + ((V[:, 2] - hc[2]) / (rz * 0.88)) ** 2
    )
    pen_pct = float(100.0 * np.mean(ell < 1.0))

    ious: List[float] = []
    depth_maes_mm: List[float] = []
    normal_errs_deg: List[float] = []
    fn_masks: List[np.ndarray] = []
    fp_rates: List[float] = []
    fn_rates: List[float] = []

    for vobs in obs_views:
        pr = rasterize_depth_and_normal(parts, vobs["camera"])
        m_gt = vobs["mask"]
        m_pr = pr["mask"]
        ious.append(compute_mask_iou(m_pr, m_gt))
        fp_rates.append(float(np.sum(m_pr & (~m_gt)) / max(int(np.sum(m_gt)), 1)))
        fn_rates.append(float(np.sum((~m_pr) & m_gt) / max(int(np.sum(m_gt)), 1)))

        both = m_gt & m_pr & np.isfinite(vobs["depth_m"]) & np.isfinite(pr["depth_m"])
        if int(np.sum(both)) > 20:
            dz_mm = np.abs(pr["depth_m"][both] - vobs["depth_m"][both]) * 1000.0
            depth_maes_mm.append(float(np.median(dz_mm)))
            cos_n = np.clip(
                np.abs(np.sum(pr["normal_world"][both].astype(np.float64) * vobs["normal_world"][both].astype(np.float64), axis=1)),
                0.0,
                1.0,
            )
            normal_errs_deg.append(float(np.mean(np.degrees(np.arccos(cos_n)))))
            # Missing or severe depth-error (>14 mm) mask for spawn_missing_locks DSL action!
            fn_m = ((~m_pr) & m_gt) | (both & (np.abs(pr["depth_m"] - vobs["depth_m"]) > 0.014))
        else:
            depth_maes_mm.append(40.0)
            normal_errs_deg.append(45.0)
            fn_m = (~m_pr) & m_gt
        fn_masks.append(fn_m)

    mean_iou = float(np.mean(ious))
    mean_depth_mm = float(np.mean(depth_maes_mm))
    mean_nrm_deg = float(np.mean(normal_errs_deg))

    gate_sil = mean_iou >= 0.85
    gate_depth = mean_depth_mm <= 6.0
    gate_nrm = mean_nrm_deg <= 24.0
    gate_anti_helmet = surf["top1_card_area_share_pct"] <= 16.0
    gate_multiscale = surf["n_cards"] >= 45 and surf["n_cards_fine_lt10cm2"] >= 5
    gate_clear = pen_pct <= 2.0
    gate_topo = bool(topo["passed"])

    r_sil = mean_iou
    r_depth = max(0.0, 1.0 - mean_depth_mm / 20.0)
    r_nrm = max(0.0, 1.0 - mean_nrm_deg / 45.0)
    r_helmet = 1.0 if surf["top1_card_area_share_pct"] <= 14.0 else max(0.0, 1.0 - (surf["top1_card_area_share_pct"] - 14.0) / 20.0)
    r_clear = max(0.0, 1.0 - pen_pct / 10.0)
    reward = 0.34 * r_sil + 0.28 * r_depth + 0.20 * r_nrm + 0.12 * r_helmet + 0.06 * r_clear
    if not gate_topo:
        reward *= 0.6

    return {
        "reward": round(float(reward), 4),
        "all_gates_passed": bool(gate_sil and gate_depth and gate_nrm and gate_anti_helmet and gate_multiscale and gate_clear and gate_topo),
        "gates": {
            "silhouette_9view": gate_sil,
            "depth_alignment": gate_depth,
            "normal_alignment": gate_nrm,
            "anti_helmet": gate_anti_helmet,
            "multi_scale": gate_multiscale,
            "skull_clearance": gate_clear,
            "topology_manifold": gate_topo,
        },
        "mean_9view_iou": round(mean_iou, 4),
        "mean_depth_mae_mm": round(mean_depth_mm, 2),
        "mean_normal_err_deg": round(mean_nrm_deg, 2),
        "mean_fp_rate": round(float(np.mean(fp_rates)), 4),
        "mean_fn_rate": round(float(np.mean(fn_rates)), 4),
        "pen_vert_pct": round(pen_pct, 2),
        "n_cards": surf["n_cards"],
        "top1_card_share_pct": surf["top1_card_area_share_pct"],
        "_fn_masks": fn_masks,
    }


def apply_per_lock_dsl_action(
    ir: HairstyleIR,
    action: Dict[str, Any],
    obs_views: List[Dict[str, Any]],
    P_surf: np.ndarray,
    N_surf: np.ndarray,
    ver: Dict[str, Any],
) -> HairstyleIR:
    """Execute structured Per-Lock Control-Point DSL operations (local VLM / RLVR action space!).

    Supported DSL opcodes:
      - 'spawn_missing_locks': back-projects Blue FN missing pixels from 2D obs -> spawns targeted HairCardTokens
      - 'refine_lock_ctrl': snaps each card's control points & normals toward observed 2D depth+normal surface
      - 'adjust_lock_width': adapts per-card transverse half-widths to close micro-gaps or trim FP bloat
    """
    op = action["op"]
    hc = np.asarray(ir.head_center_m, dtype=np.float64)
    sr = np.asarray(ir.skull_radii_m, dtype=np.float64)
    new_cards = [HairCardToken.from_dict(c.to_dict()) for c in ir.cards]

    if op == "spawn_missing_locks":
        P_fn, N_fn = backproject_mvdn_to_oriented_surface(
            obs_views,
            voxel_m=0.0040,
            max_depth_jump_m=0.018,
            min_view_cos=0.14,
            pixel_subset_masks=ver["_fn_masks"],
        )
        if len(P_fn) >= 12:
            fn_locks = decompose_oriented_surface_into_locks(
                P_fn,
                N_fn,
                hc,
                sr,
                min_lock_pts=8,
                max_half_width_front_m=0.012,
                max_half_width_side_m=0.015,
                max_half_width_back_m=0.018,
                normal_crease_cos=0.68,
            )
            next_id = max((c.card_id for c in new_cards), default=0) + 1
            max_add = int(action.get("max_new_locks", 28))
            added = 0
            for idxs, s_along in fn_locks:
                if added >= max_add:
                    break
                tok = fit_lock_cluster_to_token(
                    P_fn[idxs], N_fn[idxs], next_id, hc, sr, K=ir.n_control_pts, s_override=s_along
                )
                if tok is not None:
                    new_cards.append(tok)
                    next_id += 1
                    added += 1

    elif op == "refine_lock_ctrl":
        alpha = float(action.get("pos_snap_alpha", 0.55))
        beta = float(action.get("nrm_snap_beta", 0.50))
        tree = cKDTree(P_surf)
        rx, ry, rz = [max(float(r), 0.04) for r in sr]
        for c in new_cards:
            C = np.asarray(c.centers_m, dtype=np.float64)
            N = np.asarray(c.normals, dtype=np.float64)
            d, idx = tree.query(C, k=1)
            close = d < 0.016
            if np.any(close):
                C[close] = (1.0 - alpha) * C[close] + alpha * P_surf[idx[close]]
                # Align normal without flipping sign
                n_obs = N_surf[idx[close]]
                flip = np.sum(n_obs * N[close], axis=1) < 0.0
                n_obs = np.where(flip[:, None], -n_obs, n_obs)
                N_new = (1.0 - beta) * N[close] + beta * n_obs
                N[close] = N_new / np.maximum(np.linalg.norm(N_new, axis=1, keepdims=True), 1e-8)
            # Enforce inner skull clearance on centerline
            rel = C - hc[None, :]
            ell = np.sqrt((rel[:, 0] / (rx * 0.90)) ** 2 + (rel[:, 1] / (ry * 0.90)) ** 2 + (rel[:, 2] / (rz * 0.90)) ** 2)
            inside = ell < 1.0
            if np.any(inside):
                C[inside] = hc[None, :] + rel[inside] / np.maximum(ell[inside, None], 1e-5)
            # Light interior spline polish
            if len(C) >= 5:
                C[1:-1] = 0.15 * C[:-2] + 0.70 * C[1:-1] + 0.15 * C[2:]
            c.centers_m = C.tolist()
            c.normals = N.tolist()

    elif op == "adjust_lock_width":
        scale = float(action.get("width_scale", 1.12))
        arch_scale = float(action.get("arch_scale", 1.0))
        for c in new_cards:
            c.w_left_m = [float(np.clip(w * scale, -0.042, -0.0005)) for w in c.w_left_m]
            c.w_right_m = [float(np.clip(w * scale, 0.0005, 0.042)) for w in c.w_right_m]
            c.arch_out_m = [float(np.clip(a * arch_scale, -0.012, 0.022)) for a in c.arch_out_m]

    return HairstyleIR(
        character_id=ir.character_id,
        head_center_m=ir.head_center_m,
        skull_radii_m=ir.skull_radii_m,
        n_control_pts=ir.n_control_pts,
        source_mode=ir.source_mode,
        cards=new_cards,
    )


def reconstruct_hair_ir_from_mvdn_rlvr(
    character_id: str,
    obs_views: List[Dict[str, Any]],
    head_center: np.ndarray,
    skull_radii: np.ndarray,
) -> Tuple[HairstyleIR, List[MeshPart], Dict[str, Any], List[Dict[str, Any]]]:
    """ZERO-GT-Leakage Image-Only MV-DN Per-Lock Control-Point Reconstruction + RLVR DSL Loop."""
    hc = np.asarray(head_center, dtype=np.float64)
    sr = np.asarray(skull_radii, dtype=np.float64)

    # 1. Fuse pure 2D multi-view depth + normal buffers into oriented surface cloud
    P_surf, N_surf = backproject_mvdn_to_oriented_surface(obs_views, voxel_m=0.0038)

    # 2. Discover continuous flow-aligned ribbons & fit initial Control-Point IR
    locks = decompose_oriented_surface_into_locks(P_surf, N_surf, hc, sr)
    init_cards: List[HairCardToken] = []
    next_id = 1
    for idxs, s_along in locks:
        tok = fit_lock_cluster_to_token(P_surf[idxs], N_surf[idxs], next_id, hc, sr, K=10, s_override=s_along)
        if tok is not None:
            init_cards.append(tok)
            next_id += 1

    best_ir = HairstyleIR(
        character_id=character_id,
        head_center_m=hc.tolist(),
        skull_radii_m=sr.tolist(),
        n_control_pts=10,
        source_mode="mvdn_image_only_rlvr_v2",
        cards=init_cards,
    )
    best_parts = decode_ir_to_parts(best_ir, n_subdiv_len=14)
    best_ver = verify_mvdn_inference(best_parts, obs_views, hc, sr)

    trajectories: List[Dict[str, Any]] = []
    dsl_plan = [
        {"op": "spawn_missing_locks", "max_new_locks": 32},
        {"op": "adjust_lock_width", "width_scale": 1.16, "arch_scale": 1.05},
        {"op": "refine_lock_ctrl", "pos_snap_alpha": 0.55, "nrm_snap_beta": 0.55},
        {"op": "spawn_missing_locks", "max_new_locks": 18},
        {"op": "adjust_lock_width", "width_scale": 0.94, "arch_scale": 1.00},
    ]

    for step_idx, action in enumerate(dsl_plan, start=1):
        # Skip bloat-increasing widen if FP already exceeds FN, and skip shrink if FN exceeds FP
        if action["op"] == "adjust_lock_width":
            if action["width_scale"] > 1.0 and best_ver["mean_fp_rate"] > best_ver["mean_fn_rate"] + 0.04:
                action = {"op": "adjust_lock_width", "width_scale": 0.92, "arch_scale": 1.0}
            elif action["width_scale"] < 1.0 and best_ver["mean_fn_rate"] > best_ver["mean_fp_rate"] + 0.04:
                action = {"op": "adjust_lock_width", "width_scale": 1.10, "arch_scale": 1.0}

        cand_ir = apply_per_lock_dsl_action(best_ir, action, obs_views, P_surf, N_surf, best_ver)
        cand_parts = decode_ir_to_parts(cand_ir, n_subdiv_len=12)
        cand_ver = verify_mvdn_inference(cand_parts, obs_views, hc, sr)

        accepted = cand_ver["reward"] > best_ver["reward"] + 1e-4
        trajectories.append({
            "character_id": character_id,
            "step": step_idx,
            "dsl_action": action,
            "prev_reward": best_ver["reward"],
            "new_reward": cand_ver["reward"],
            "reward_delta": round(cand_ver["reward"] - best_ver["reward"], 4),
            "accepted": accepted,
            "n_cards": cand_ver["n_cards"],
            "mean_9view_iou": cand_ver["mean_9view_iou"],
            "mean_depth_mae_mm": cand_ver["mean_depth_mae_mm"],
            "mean_normal_err_deg": cand_ver["mean_normal_err_deg"],
            "top1_card_share_pct": cand_ver["top1_card_share_pct"],
            "all_gates_passed": cand_ver["all_gates_passed"],
        })
        if accepted:
            best_ir = cand_ir
            best_parts = cand_parts
            best_ver = cand_ver

    return best_ir, best_parts, best_ver, trajectories


# ---------------------------------------------------------------------------
# 5. Offline Apples-to-Apples Audit Helper & 3-Way Benchmark Runner
# ---------------------------------------------------------------------------
def evaluate_hair_parts_vs_gt(
    cid: str,
    parts: List[MeshPart],
    V_gt: np.ndarray,
    F_gt: np.ndarray,
    gt_surf: Dict[str, Any],
    pts_gt: np.ndarray,
    nrm_gt: np.ndarray,
    gt_hc: np.ndarray,
    gt_crown: np.ndarray,
    cams_head: Dict[str, Any],
    palette: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], np.ndarray]:
    """Run exact hair_surface_forensic_audit metrics on reconstructed MeshParts vs GT VRM."""
    V_pr, F_pr, _ = combine_hair_parts(parts)
    pr_surf = analyze_hair_surfaces(V_pr, F_pr, weld_tol_m=1e-4)
    pts_pr, nrm_pr = sample_surface_points(pr_surf["_Vw"], pr_surf["_Fw"], n_samples=12000, seed=202)

    m3d_world = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr, nrm_pr)
    pr_crown = np.array([np.median(pts_pr[:, 0]), np.median(pts_pr[:, 1]), np.percentile(pts_pr[:, 2], 98.0)])
    shift = gt_crown - pr_crown
    pts_pr_al = pts_pr + shift[None, :]
    m3d_aligned = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr_al, nrm_pr)

    m_f_gt = pts_gt[:, 1] < gt_hc[1]
    m_f_pr_w = pts_pr[:, 1] < gt_hc[1]
    m_f_pr = pts_pr_al[:, 1] < gt_hc[1]
    m3d_front_w = compute_3d_surface_metrics(pts_gt[m_f_gt], nrm_gt[m_f_gt], pts_pr[m_f_pr_w], nrm_pr[m_f_pr_w])
    m3d_front = compute_3d_surface_metrics(pts_gt[m_f_gt], nrm_gt[m_f_gt], pts_pr_al[m_f_pr], nrm_pr[m_f_pr])

    gt_part = _make_card_colored_part(gt_surf["_Vw"], gt_surf["_Fw"], gt_surf["_f_rank"], "gt")
    pr_part = _make_card_colored_part(pr_surf["_Vw"], pr_surf["_Fw"], pr_surf["_f_rank"], "pr")

    ious_5 = {}
    renders = {}
    for vname in VIEWS_5:
        cam = cams_head[vname]["camera"]
        im_gt, mk_gt, _ = _render_card_colored(gt_part, cam, palette)
        im_pr, mk_pr, _ = _render_card_colored(pr_part, cam, palette)
        ious_5[vname] = round(compute_mask_iou(mk_pr, mk_gt), 3)
        if vname in ("front_0deg", "oblique_30deg", "left_90deg"):
            renders[f"gt_{vname}"] = im_gt
            renders[f"pr_{vname}"] = im_pr

    bangs = _front_bangs_profile_correlation(gt_part, pr_part, cams_head["front_0deg"]["camera"], float(gt_hc[1]))

    metrics = {
        "n_cards": pr_surf["n_cards"],
        "cards_macro": pr_surf["n_cards_macro_ge40cm2"],
        "cards_medium": pr_surf["n_cards_medium_10_40cm2"],
        "cards_fine": pr_surf["n_cards_fine_lt10cm2"],
        "n_tris": pr_surf["n_tris"],
        "top1_share_pct": pr_surf["top1_card_area_share_pct"],
        "world_cd_mm": m3d_world["cd_sym_mm"],
        "world_hd95_mm": m3d_world["hd95_mm"],
        "world_fscore_5mm": m3d_world["fscore_5mm"],
        "world_fscore_10mm": m3d_world["fscore_10mm"],
        "world_normal_err_deg": m3d_world["normal_err_deg"],
        "world_front_cd_mm": m3d_front_w["cd_sym_mm"],
        "al_cd_mm": m3d_aligned["cd_sym_mm"],
        "al_hd95_mm": m3d_aligned["hd95_mm"],
        "fscore_5mm": m3d_aligned["fscore_5mm"],
        "fscore_10mm": m3d_aligned["fscore_10mm"],
        "normal_err_deg": m3d_aligned["normal_err_deg"],
        "front_cd_mm": m3d_front["cd_sym_mm"],
        "hair_5view_iou": round(float(np.mean(list(ious_5.values()))), 3),
        "front_half_iou": bangs["front_half_hair_iou"],
        "bangs_r": bangs["bangs_tip_corr_r"],
        "bangs_mae_px": bangs["bangs_tip_mae_px"],
    }
    return metrics, renders, (pts_pr - pr_crown[None, :])


def export_parts_obj(parts: Sequence[MeshPart], out_path: Path, header: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {header}\n"]
    v_off = 1
    for p in parts:
        lines.append(f"g {p.name}\n")
        for v in p.vertices:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in p.faces:
            lines.append(f"f {int(f[0]) + v_off} {int(f[1]) + v_off} {int(f[2]) + v_off}\n")
        v_off += len(p.vertices)
    out_path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_V2_MESH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_BLENDER_DIR.mkdir(parents=True, exist_ok=True)

    # Load v1 baseline verbatim
    v1_rows: Dict[str, Dict[str, float]] = {}
    with (DATA_DIR / "hair_rlvr_v1_audit.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v1_rows[r["character_id"]] = {k: (float(v) if k != "character_id" else v) for k, v in r.items()}

    rng_pal = np.random.default_rng(2026)
    base_tab = (plt.cm.tab20(np.linspace(0, 1, 20))[:, :3] * 255).astype(np.uint8)
    extra = rng_pal.integers(55, 230, size=(300, 3), dtype=np.uint8)
    palette = np.vstack([base_tab, extra])

    ablation_rows: List[Dict[str, Any]] = []
    ir_corpus: Dict[str, Any] = {"schema": "HairCard-IR-v2", "n_characters": len(CHARS), "characters": {}}
    all_v2_trajs: List[Dict[str, Any]] = []
    v2_rsi_telemetry: Dict[str, List[Dict[str, Any]]] = {
        "Silhouette_9View": [],
        "Depth_Alignment": [],
        "Normal_Alignment": [],
        "Crown_AntiHelmet": [],
        "MultiScale_Topology": [],
        "Skull_Clearance": [],
    }

    gallery_panels: Dict[str, Dict[str, np.ndarray]] = {}
    gt_pts_map: Dict[str, np.ndarray] = {}
    v2_pts_map: Dict[str, np.ndarray] = {}
    ir_pts_map: Dict[str, np.ndarray] = {}

    # Also load v1 meshes for exact visual side-by-side in the 4-column gallery
    v1_mesh_dir = ASSETS_DIR / "hair_rlvr_v1_meshes"

    def load_obj_simple(p: Path) -> Tuple[np.ndarray, np.ndarray]:
        vs, fs = [], []
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("v "):
                sp = ln.split()
                vs.append([float(sp[1]), float(sp[2]), float(sp[3])])
            elif ln.startswith("f "):
                sp = ln.split()[1:]
                fs.append([int(x.split("/")[0]) - 1 for x in sp[:3]])
        return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int32)

    for cid in CHARS:
        tc = time.time()
        V_gt, F_gt, _ = load_gt_hair_only_aligned(cid)
        gtq = json.loads((DS_DIR / cid / "gt_quantization.json").read_text())
        gt_ho = np.asarray(gtq["head_origin_m"], dtype=np.float64)
        gt_hc = gt_ho + np.array([0.0, 0.5 * gtq["skull_depth_m"], 0.55 * gtq["skull_height_m"]])
        gt_sr = np.array([0.50 * gtq["head_width_m"], 0.50 * gtq["skull_depth_m"], 0.49 * gtq["skull_height_m"]])
        cams_head = json.loads((DS_DIR / cid / "cameras_and_keypoints_2d.json").read_text())["head_views"]

        # Filter floor stray vertex for clean GT surface analysis? Keep exact same GT as forensic audit for apples-to-apples!
        gt_surf = analyze_hair_surfaces(V_gt, F_gt, weld_tol_m=1e-4)
        pts_gt, nrm_gt = sample_surface_points(gt_surf["_Vw"], gt_surf["_Fw"], n_samples=12000, seed=101)
        gt_crown = np.array([np.median(pts_gt[:, 0]), np.median(pts_gt[:, 1]), np.percentile(pts_gt[:, 2], 98.0)])
        gt_pts_map[cid] = pts_gt - gt_crown[None, :]

        # --- Experiment B: IR v2 Representation Ceiling (Data RSI Artist Tokenizer -> Pure Parametric Decode) ---
        ir_gt = tokenize_hair_mesh_to_ir(V_gt, F_gt, cid, gt_hc, gt_sr, K=12)
        ir_corpus["characters"][cid] = ir_gt.to_dict()
        ir_parts = decode_ir_to_parts(ir_gt, n_subdiv_len=14)
        m_ir, r_ir, pts_ir_norm = evaluate_hair_parts_vs_gt(
            cid, ir_parts, V_gt, F_gt, gt_surf, pts_gt, nrm_gt, gt_hc, gt_crown, cams_head, palette
        )
        ir_pts_map[cid] = pts_ir_norm
        export_parts_obj(ir_parts, OUT_V2_MESH_DIR / f"{cid}_ir_v2_ceiling.obj", f"HairCard-IR v2 Ceiling {cid}")

        # --- Experiment C: HairCard-RLVR v2 (ZERO 3D GT! Pure 2D Multi-View Depth+Normal + Per-Lock RLVR) ---
        obs_views = render_multiview_dn_observations(V_gt, F_gt, gt_hc, img_size=208)
        v2_ir, v2_parts, v2_inf_ver, v2_trajs = reconstruct_hair_ir_from_mvdn_rlvr(cid, obs_views, gt_hc, gt_sr)
        all_v2_trajs.extend(v2_trajs)
        m_v2, r_v2, pts_v2_norm = evaluate_hair_parts_vs_gt(
            cid, v2_parts, V_gt, F_gt, gt_surf, pts_gt, nrm_gt, gt_hc, gt_crown, cams_head, palette
        )
        v2_pts_map[cid] = pts_v2_norm
        export_parts_obj(v2_parts, OUT_V2_MESH_DIR / f"{cid}_rlvr_v2_mvdn.obj", f"HairCard-RLVR v2 MV-DN {cid}")
        (OUT_V2_MESH_DIR / f"{cid}_rlvr_v2_ir.json").write_text(json.dumps(v2_ir.to_dict(), indent=2), encoding="utf-8")

        # Export ready-to-run Blender Curve+Bevel script for SampleA as reference template
        if cid == "Anima_SampleA":
            export_ir_to_blender_script(
                OUT_V2_MESH_DIR / f"{cid}_rlvr_v2_ir.json",
                OUT_BLENDER_DIR / "import_haircard_ir_blender.py",
            )

        # Render v1 front + oblique for exact 4-column visual comparison
        V_v1, F_v1 = load_obj_simple(v1_mesh_dir / f"{cid}_hair_only.obj")
        v1_surf = analyze_hair_surfaces(V_v1, F_v1, weld_tol_m=1e-4)
        v1_part = _make_card_colored_part(v1_surf["_Vw"], v1_surf["_Fw"], v1_surf["_f_rank"], "v1")
        im_v1_f, _, _ = _render_card_colored(v1_part, cams_head["front_0deg"]["camera"], palette)
        im_v1_o, _, _ = _render_card_colored(v1_part, cams_head["oblique_30deg"]["camera"], palette)

        gallery_panels[cid] = {
            "gt_f": r_v2["gt_front_0deg"],
            "gt_o": r_v2["gt_oblique_30deg"],
            "v1_f": im_v1_f,
            "v1_o": im_v1_o,
            "v2_f": r_v2["pr_front_0deg"],
            "v2_o": r_v2["pr_oblique_30deg"],
            "ir_f": r_ir["pr_front_0deg"],
            "ir_o": r_ir["pr_oblique_30deg"],
        }

        # RSI Quadrant Telemetry for v2
        g = v2_inf_ver["gates"]
        v2_rsi_telemetry["Silhouette_9View"].append({"cid": cid, "pass": g["silhouette_9view"], "iou_9v": v2_inf_ver["mean_9view_iou"]})
        v2_rsi_telemetry["Depth_Alignment"].append({"cid": cid, "pass": g["depth_alignment"], "depth_mae_mm": v2_inf_ver["mean_depth_mae_mm"]})
        v2_rsi_telemetry["Normal_Alignment"].append({"cid": cid, "pass": g["normal_alignment"], "nrm_err_deg": v2_inf_ver["mean_normal_err_deg"]})
        v2_rsi_telemetry["Crown_AntiHelmet"].append({"cid": cid, "pass": g["anti_helmet"], "top1_pct": m_v2["top1_share_pct"]})
        v2_rsi_telemetry["MultiScale_Topology"].append({"cid": cid, "pass": g["multi_scale"] and g["topology_manifold"], "n_cards": m_v2["n_cards"], "n_fine": m_v2["cards_fine"]})
        v2_rsi_telemetry["Skull_Clearance"].append({"cid": cid, "pass": g["skull_clearance"], "pen_pct": v2_inf_ver["pen_vert_pct"]})

        v1 = v1_rows[cid]
        row = {
            "character_id": cid,
            "gt_n_cards": gt_surf["n_cards"],
            # v1 (Binary Masks + Voxel + 15 Global Knobs)
            "v1_world_cd_mm": v1["v1_world_cd_mm"],
            "v1_al_cd_mm": v1["v1_al_cd_mm"],
            "v1_fscore_5mm": v1["v1_fscore_5mm"],
            "v1_fscore_10mm": v1["v1_fscore_10mm"],
            "v1_normal_err_deg": v1["v1_normal_err_deg"],
            "v1_front_cd_mm": v1["v1_front_cd_mm"],
            "v1_hair_5view_iou": v1["v1_hair_5view_iou"],
            "v1_front_half_iou": v1["v1_front_half_iou"],
            "v1_bangs_r": v1["v1_bangs_r"],
            "v1_bangs_mae_px": v1["v1_bangs_mae_px"],
            "v1_top1_share_pct": v1["v1_top1_share_pct"],
            # v2 (ZERO 3D GT! Pure 2D Multi-View Depth+Normal + Per-Lock Control-Point RLVR)
            "v2_rlvr_reward": v2_inf_ver["reward"],
            "v2_all_gates": int(v2_inf_ver["all_gates_passed"]),
            "v2_n_cards": m_v2["n_cards"],
            "v2_cards_fine": m_v2["cards_fine"],
            "v2_top1_share_pct": m_v2["top1_share_pct"],
            "v2_world_cd_mm": m_v2["world_cd_mm"],
            "v2_world_fscore_5mm": m_v2["world_fscore_5mm"],
            "v2_world_fscore_10mm": m_v2["world_fscore_10mm"],
            "v2_world_normal_err_deg": m_v2["world_normal_err_deg"],
            "v2_al_cd_mm": m_v2["al_cd_mm"],
            "v2_al_hd95_mm": m_v2["al_hd95_mm"],
            "v2_fscore_5mm": m_v2["fscore_5mm"],
            "v2_fscore_10mm": m_v2["fscore_10mm"],
            "v2_normal_err_deg": m_v2["normal_err_deg"],
            "v2_front_cd_mm": m_v2["front_cd_mm"],
            "v2_hair_5view_iou": m_v2["hair_5view_iou"],
            "v2_front_half_iou": m_v2["front_half_iou"],
            "v2_bangs_r": m_v2["bangs_r"],
            "v2_bangs_mae_px": m_v2["bangs_mae_px"],
            # IR v2 Ceiling (Control-Point Hair-Card Representation Capacity)
            "ir_n_cards": m_ir["n_cards"],
            "ir_top1_share_pct": m_ir["top1_share_pct"],
            "ir_world_cd_mm": m_ir["world_cd_mm"],
            "ir_world_fscore_5mm": m_ir["world_fscore_5mm"],
            "ir_world_fscore_10mm": m_ir["world_fscore_10mm"],
            "ir_world_normal_err_deg": m_ir["world_normal_err_deg"],
            "ir_al_cd_mm": m_ir["al_cd_mm"],
            "ir_fscore_5mm": m_ir["fscore_5mm"],
            "ir_fscore_10mm": m_ir["fscore_10mm"],
            "ir_normal_err_deg": m_ir["normal_err_deg"],
            "ir_hair_5view_iou": m_ir["hair_5view_iou"],
            "ir_front_half_iou": m_ir["front_half_iou"],
            "ir_bangs_r": m_ir["bangs_r"],
            "ir_bangs_mae_px": m_ir["bangs_mae_px"],
        }
        ablation_rows.append(row)
        print(
            f"[{cid:<16}] ({time.time()-tc:4.1f}s) | "
            f"W-CD(mm): v1={row['v1_world_cd_mm']:5.2f} -> v2={row['v2_world_cd_mm']:5.2f} (IR={row['ir_world_cd_mm']:4.2f}) | "
            f"F5: v1={row['v1_fscore_5mm']:.3f} -> v2={row['v2_fscore_5mm']:.3f} (IR={row['ir_fscore_5mm']:.3f}) | "
            f"Nrm: v1={row['v1_normal_err_deg']:5.1f} -> v2={row['v2_normal_err_deg']:5.1f} (IR={row['ir_normal_err_deg']:4.1f}) | "
            f"IoU5: v1={row['v1_hair_5view_iou']:.3f} -> v2={row['v2_hair_5view_iou']:.3f} (IR={row['ir_hair_5view_iou']:.3f}) | "
            f"Bangs r: v1={row['v1_bangs_r']:+.3f} -> v2={row['v2_bangs_r']:+.3f} (IR={row['ir_bangs_r']:+.3f})"
        )

    # Cross-character Rank-1 retrieval & diversity for v2
    def eval_retrieval(pr_map: Dict[str, np.ndarray]) -> Tuple[int, float, float, float]:
        n = len(CHARS)
        cd_pr_gt = np.zeros((n, n), dtype=np.float64)
        cd_pr_pr = np.zeros((n, n), dtype=np.float64)
        cd_gt_gt = np.zeros((n, n), dtype=np.float64)
        t_gt = {c: cKDTree(gt_pts_map[c]) for c in CHARS}
        t_pr = {c: cKDTree(pr_map[c]) for c in CHARS}
        for i, ca in enumerate(CHARS):
            for j, cb in enumerate(CHARS):
                d1, _ = t_gt[cb].query(pr_map[ca], k=1)
                d2, _ = t_pr[ca].query(gt_pts_map[cb], k=1)
                cd_pr_gt[i, j] = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) * 1000.0
                if i != j:
                    p1, _ = t_pr[cb].query(pr_map[ca], k=1)
                    p2, _ = t_pr[ca].query(pr_map[cb], k=1)
                    cd_pr_pr[i, j] = 0.5 * (float(np.mean(p1)) + float(np.mean(p2))) * 1000.0
                    g1, _ = t_gt[cb].query(gt_pts_map[ca], k=1)
                    g2, _ = t_gt[ca].query(gt_pts_map[cb], k=1)
                    cd_gt_gt[i, j] = 0.5 * (float(np.mean(g1)) + float(np.mean(g2))) * 1000.0
        off = ~np.eye(n, dtype=bool)
        hits = int(sum(int(np.argmin(cd_pr_gt[i])) == i for i in range(n)))
        g_div = float(np.mean(cd_gt_gt[off]))
        p_div = float(np.mean(cd_pr_pr[off]))
        return hits, g_div, p_div, p_div / max(g_div, 1e-6)

    v2_r1, g_div, v2_div, v2_div_ratio = eval_retrieval(v2_pts_map)
    ir_r1, _, ir_div, ir_div_ratio = eval_retrieval(ir_pts_map)

    # Save CSV, JSON, Data RSI IR Corpus, and Per-Lock Trajectories JSONL
    csv_path = DATA_DIR / "hair_rsi_v2_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    def mean_col(k: str) -> float:
        return round(float(np.mean([r[k] for r in ablation_rows])), 4)

    rsi_v2_summary: Dict[str, Any] = {}
    for dim, recs in v2_rsi_telemetry.items():
        rate = float(np.mean([1.0 if r["pass"] else 0.0 for r in recs]))
        quad = "Q1_HighAI_LowHuman" if rate >= 0.80 else ("Q2_ActivationNeeded" if rate >= 0.40 else "Q3_ExpertDemoNeeded")
        rsi_v2_summary[dim] = {
            "ai_hit_rate": round(rate, 3),
            "n_passed": int(sum(1 for r in recs if r["pass"])),
            "n_total": len(recs),
            "rsi_quadrant": quad,
            "per_character": recs,
        }

    summary_json = {
        "rows": ablation_rows,
        "aggregates": {
            "v1_world_cd_mm": mean_col("v1_world_cd_mm"),
            "v2_world_cd_mm": mean_col("v2_world_cd_mm"),
            "ir_world_cd_mm": mean_col("ir_world_cd_mm"),
            "v1_al_cd_mm": mean_col("v1_al_cd_mm"),
            "v2_al_cd_mm": mean_col("v2_al_cd_mm"),
            "ir_al_cd_mm": mean_col("ir_al_cd_mm"),
            "v1_fscore_5mm": mean_col("v1_fscore_5mm"),
            "v2_fscore_5mm": mean_col("v2_fscore_5mm"),
            "ir_fscore_5mm": mean_col("ir_fscore_5mm"),
            "v1_fscore_10mm": mean_col("v1_fscore_10mm"),
            "v2_fscore_10mm": mean_col("v2_fscore_10mm"),
            "ir_fscore_10mm": mean_col("ir_fscore_10mm"),
            "v1_normal_err_deg": mean_col("v1_normal_err_deg"),
            "v2_normal_err_deg": mean_col("v2_normal_err_deg"),
            "ir_normal_err_deg": mean_col("ir_normal_err_deg"),
            "v1_hair_5view_iou": mean_col("v1_hair_5view_iou"),
            "v2_hair_5view_iou": mean_col("v2_hair_5view_iou"),
            "ir_hair_5view_iou": mean_col("ir_hair_5view_iou"),
            "v1_front_half_iou": mean_col("v1_front_half_iou"),
            "v2_front_half_iou": mean_col("v2_front_half_iou"),
            "ir_front_half_iou": mean_col("ir_front_half_iou"),
            "v1_bangs_r": mean_col("v1_bangs_r"),
            "v2_bangs_r": mean_col("v2_bangs_r"),
            "ir_bangs_r": mean_col("ir_bangs_r"),
            "v1_bangs_mae_px": mean_col("v1_bangs_mae_px"),
            "v2_bangs_mae_px": mean_col("v2_bangs_mae_px"),
            "ir_bangs_mae_px": mean_col("ir_bangs_mae_px"),
            "v1_top1_share_pct": mean_col("v1_top1_share_pct"),
            "v2_top1_share_pct": mean_col("v2_top1_share_pct"),
            "ir_top1_share_pct": mean_col("ir_top1_share_pct"),
            "v2_rank1_hits": v2_r1,
            "v2_diversity_ratio": round(v2_div_ratio, 3),
            "ir_rank1_hits": ir_r1,
            "ir_diversity_ratio": round(ir_div_ratio, 3),
            "gt_inter_diversity_mm": round(g_div, 2),
        },
        "rsi_v2_quadrants": rsi_v2_summary,
    }
    (DATA_DIR / "hair_rsi_v2_ablation.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (DATA_DIR / "vrm_hair_ir_v2_corpus.json").write_text(json.dumps(ir_corpus, indent=2), encoding="utf-8")
    with (DATA_DIR / "hair_rlvr_v2_trajectories.jsonl").open("w", encoding="utf-8") as f:
        for tr in all_v2_trajs:
            f.write(json.dumps(tr) + "\n")

    print("\n=== 3-WAY RSI ABLATION SUMMARY (n = 6 Head-Removed GT VRMs) ===")
    agg = summary_json["aggregates"]
    print(f"  World 3D CD (mm)   : v1={agg['v1_world_cd_mm']:.2f}  ->  v2(MV-DN)={agg['v2_world_cd_mm']:.2f}  |  IR-v2 Ceiling={agg['ir_world_cd_mm']:.2f}")
    print(f"  Aligned 3D CD (mm) : v1={agg['v1_al_cd_mm']:.2f}  ->  v2(MV-DN)={agg['v2_al_cd_mm']:.2f}  |  IR-v2 Ceiling={agg['ir_al_cd_mm']:.2f}")
    print(f"  F-Score @ 5 mm     : v1={agg['v1_fscore_5mm']:.3f}  ->  v2(MV-DN)={agg['v2_fscore_5mm']:.3f}  |  IR-v2 Ceiling={agg['ir_fscore_5mm']:.3f}")
    print(f"  F-Score @ 10 mm    : v1={agg['v1_fscore_10mm']:.3f}  ->  v2(MV-DN)={agg['v2_fscore_10mm']:.3f}  |  IR-v2 Ceiling={agg['ir_fscore_10mm']:.3f}")
    print(f"  Normal Error (deg) : v1={agg['v1_normal_err_deg']:.2f}  ->  v2(MV-DN)={agg['v2_normal_err_deg']:.2f}  |  IR-v2 Ceiling={agg['ir_normal_err_deg']:.2f}")
    print(f"  5-View Hair IoU    : v1={agg['v1_hair_5view_iou']:.3f}  ->  v2(MV-DN)={agg['v2_hair_5view_iou']:.3f}  |  IR-v2 Ceiling={agg['ir_hair_5view_iou']:.3f}")
    print(f"  Front-Half IoU     : v1={agg['v1_front_half_iou']:.3f}  ->  v2(MV-DN)={agg['v2_front_half_iou']:.3f}  |  IR-v2 Ceiling={agg['ir_front_half_iou']:.3f}")
    print(f"  Bangs Tip Corr r   : v1={agg['v1_bangs_r']:.3f}  ->  v2(MV-DN)={agg['v2_bangs_r']:.3f}  |  IR-v2 Ceiling={agg['ir_bangs_r']:.3f}")
    print(f"  Bangs Tip MAE (px) : v1={agg['v1_bangs_mae_px']:.2f}  ->  v2(MV-DN)={agg['v2_bangs_mae_px']:.2f}  |  IR-v2 Ceiling={agg['ir_bangs_mae_px']:.2f}")
    print(f"  Top-1 Card Share % : v1={agg['v1_top1_share_pct']:.1f}%  ->  v2(MV-DN)={agg['v2_top1_share_pct']:.1f}%  |  IR-v2 Ceiling={agg['ir_top1_share_pct']:.1f}%")
    print(f"  Rank-1 Retrieval   : v1=5/6   ->  v2(MV-DN)={v2_r1}/6 (div={v2_div_ratio:.3f})  |  IR-v2={ir_r1}/6 (div={ir_div_ratio:.3f})")
    print(f"  RSI v2 Quadrants   : " + ", ".join(f"{k}={v['n_passed']}/{v['n_total']}({v['rsi_quadrant']})" for k, v in rsi_v2_summary.items()))
    print(f"  Total runtime      : {time.time() - t0:.1f}s")

    # --- Figure 1: 4-Column Side-by-Side Visual Proof Gallery (Front + Oblique per Character) ---
    fig, axes = plt.subplots(len(CHARS), 8, figsize=(21.5, 16.5), dpi=150)
    col_titles = [
        "GT (Front)", "GT (Oblique)",
        "v1 Masks+15Knobs\n(Front)", "v1 Masks+15Knobs\n(Oblique)",
        "v2 MV-DN+PerLock\n(Front, 0 GT)", "v2 MV-DN+PerLock\n(Oblique, 0 GT)",
        "IR-v2 Ceiling\n(Front)", "IR-v2 Ceiling\n(Oblique)",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=9.5, fontweight="bold", pad=6)

    keys = ["gt_f", "gt_o", "v1_f", "v1_o", "v2_f", "v2_o", "ir_f", "ir_o"]
    for ri, cid in enumerate(CHARS):
        row = ablation_rows[ri]
        for ci, k in enumerate(keys):
            ax = axes[ri, ci]
            ax.imshow(gallery_panels[cid][k])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#444444" if ci in (0, 1) else ("#cc5544" if ci in (2, 3) else ("#1f77b4" if ci in (4, 5) else "#2e8b57")))
                sp.set_linewidth(1.4)
        axes[ri, 0].set_ylabel(
            f"{cid}\nCD: {row['v1_world_cd_mm']:.1f}->{row['v2_world_cd_mm']:.1f}mm\n(IR:{row['ir_world_cd_mm']:.1f}mm)",
            fontsize=8.5,
            fontweight="bold",
        )
    fig.suptitle("Head-Removed Hair 3-Way RSI Ablation: GT vs v1 vs v2 vs IR-v2", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
    fig.savefig(ASSETS_DIR / "hair_rsi_v2_ablation_gallery.png", dpi=160)
    fig.savefig(ASSETS_DIR / "hair_rsi_v2_ablation_gallery.svg")
    plt.close(fig)

    # --- Figure 2: Quantitative Causal Decomposition Chart ---
    fig2, axs = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    x = np.arange(len(CHARS))
    w_bar = 0.26
    short_names = [c.replace("_VRM1", "").replace("Anima_", "") for c in CHARS]

    # Panel A: World 3D Chamfer Distance (mm, lower is better)
    ax = axs[0, 0]
    ax.bar(x - w_bar, [r["v1_world_cd_mm"] for r in ablation_rows], w_bar, label="v1 (Masks + 15 Knobs)", color="#d96b52")
    ax.bar(x, [r["v2_world_cd_mm"] for r in ablation_rows], w_bar, label="v2 (2D MV-DN + Per-Lock RLVR)", color="#2b7bba")
    ax.bar(x + w_bar, [r["ir_world_cd_mm"] for r in ablation_rows], w_bar, label="IR-v2 Ceiling (Control-Point Tokens)", color="#2e9460")
    ax.set_ylabel("World 3D Chamfer Distance (mm)")
    ax.set_title("A. 3D Surface Error Breakdown (Lower Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: F-Score @ 5 mm (higher is better)
    ax = axs[0, 1]
    ax.bar(x - w_bar, [r["v1_fscore_5mm"] for r in ablation_rows], w_bar, label="v1", color="#d96b52")
    ax.bar(x, [r["v2_fscore_5mm"] for r in ablation_rows], w_bar, label="v2 (0 GT)", color="#2b7bba")
    ax.bar(x + w_bar, [r["ir_fscore_5mm"] for r in ablation_rows], w_bar, label="IR-v2 Ceiling", color="#2e9460")
    ax.set_ylabel("F-Score @ 5 mm (0-1)")
    ax.set_title("B. Fine 5 mm Surface Precision/Recall (Higher Better)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: 3D Normal Angular Error (deg, lower is better)
    ax = axs[1, 0]
    ax.bar(x - w_bar, [r["v1_normal_err_deg"] for r in ablation_rows], w_bar, label="v1", color="#d96b52")
    ax.bar(x, [r["v2_normal_err_deg"] for r in ablation_rows], w_bar, label="v2 (0 GT)", color="#2b7bba")
    ax.bar(x + w_bar, [r["ir_normal_err_deg"] for r in ablation_rows], w_bar, label="IR-v2 Ceiling", color="#2e9460")
    ax.set_ylabel("Surface Normal Angular Error (deg)")
    ax.set_title("C. Surface Normal Fidelity (Lower Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Front Bangs Tip Correlation r & 5-View IoU (Aggregate Jump)
    ax = axs[1, 1]
    metric_labels = ["5-View IoU", "Front-Half IoU", "Bangs Tip r", "F-Score @ 10 mm"]
    v1_agg = [agg["v1_hair_5view_iou"], agg["v1_front_half_iou"], agg["v1_bangs_r"], agg["v1_fscore_10mm"]]
    v2_agg = [agg["v2_hair_5view_iou"], agg["v2_front_half_iou"], agg["v2_bangs_r"], agg["v2_fscore_10mm"]]
    ir_agg = [agg["ir_hair_5view_iou"], agg["ir_front_half_iou"], agg["ir_bangs_r"], agg["ir_fscore_10mm"]]
    xm = np.arange(len(metric_labels))
    ax.bar(xm - w_bar, v1_agg, w_bar, label="v1 (Masks + 15 Knobs)", color="#d96b52")
    ax.bar(xm, v2_agg, w_bar, label="v2 (2D MV-DN + Per-Lock RLVR)", color="#2b7bba")
    ax.bar(xm + w_bar, ir_agg, w_bar, label="IR-v2 Ceiling", color="#2e9460")
    for xi, (a1, a2, a3) in enumerate(zip(v1_agg, v2_agg, ir_agg)):
        ax.text(xi - w_bar, a1 + 0.02, f"{a1:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi, a2 + 0.02, f"{a2:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi + w_bar, a3 + 0.02, f"{a3:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Score (0-1)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("D. Aggregate Leap: v1 -> v2 (Image-Only) -> IR-v2")
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig2.suptitle("RSI Causal Ablation: Representation vs Observation vs Per-Lock DSL", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig2.savefig(ASSETS_DIR / "hair_rsi_v2_ablation_metrics.png", dpi=160)
    fig2.savefig(ASSETS_DIR / "hair_rsi_v2_ablation_metrics.svg")
    plt.close(fig2)
    print("Saved ablation CSV/JSON/JSONL/IR-corpus and PNG/SVG figures successfully.")


if __name__ == "__main__":
    main()
