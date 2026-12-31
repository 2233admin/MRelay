#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whorl-Anchored Multi-Scale HairCardSet Parametric Engine (Head-Removed Hair-Only Core).

Replaces monolithic helmet shells (hood_crown) and protruding scalp-cup combs with a
native anime lock-by-lock (房単位) 5-parameter (x, y, z, width, thickness) HairCardSet:
  1. Strictly 2D-Image-Observing Extraction (ZERO 3D GT leakage):
     - Multi-view occlusion-aware 3D hair shell carving (84x84x104 grid fusing high-res
       head_views + full_views for long hair, ponytails, twin-tails, and rat-tails).
     - 2D Gabor / structure-tensor hair-flow orientation field from RGB + lineart.
     - Pixel-accurate front bangs lower fringe profile z_tip(x) + clump peak detection.
     - Automatic core-canopy vs protruding appendage (tail/tuft) 3D skeleton decomposition.
  2. Multi-Scale Whorl-Anchored Ribbon Synthesis (Macro + Medium + Fine + Tail Bundles):
     - Zero monolithic cap (top-1 card area share strictly bounded ~3%-14%).
     - Zero fake scalp-cup comb protruding below jaw.
     - Every lock originates at crown whorl / parting ridge, hugs the carved skull-cleared
       hair envelope, carries an arched-V anime blade cross-section for crisp specular
       ridges, and tapers smoothly to a pointed tip matching observed fringe & hem curves.
  3. Explicit JSON-Serializable Action/Parameter Vector (`HairStyleParams`) designed for
     closed-loop RLVR refinement by a local open-source VLM or deterministic search policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, gaussian_filter1d, label as nd_label
from scipy.spatial import cKDTree

from unit_pipeline.geom_core import (
    MeshPart,
    compute_vertex_normals,
    project_points_ortho,
    quads_to_tris,
)
from unit_pipeline.unit0_decomposer import (
    PART_ACCESSORY,
    PART_BG,
    PART_BODY_SKIN,
    PART_CLOTH,
    PART_EYE,
    PART_FACE_SKIN,
    PART_HAIR,
    VIEWS_5,
    _load_mask,
)


# ---------------------------------------------------------------------------
# 1. Explicit Parametric Hair Style State (RLVR Policy Action Space)
# ---------------------------------------------------------------------------
@dataclass
class HairStyleParams:
    """Interpretable JSON-serializable hair-card program controlled by RLVR Policy."""

    whorl_x_mm: float = 0.0
    whorl_y_mm: float = 12.0
    crown_loft_bias_mm: float = 0.0
    radial_scale_front: float = 1.00
    radial_scale_side: float = 1.00
    radial_scale_back: float = 1.00
    bangs_depth_offset_mm: float = 0.0
    bangs_tip_z_offset_mm: float = 0.0
    bangs_sweep_bias: float = 0.0
    side_drop_z_offset_mm: float = 0.0
    back_drop_z_offset_mm: float = 0.0
    side_curl_inward_mm: float = 2.0
    back_flare_mm: float = 0.0
    card_width_scale: float = 1.00
    ridge_thickness_mm: float = 5.5
    layer_radial_spread_mm: float = 4.5
    n_macro_front: int = 12
    n_macro_side_each: int = 6
    n_macro_back: int = 16
    n_medium_cards: int = 24
    n_fine_cards: int = 12
    tail_radius_scale: float = 1.00
    tail_cards_per_bundle: int = 8

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HairStyleParams":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def apply_delta(self, delta: Dict[str, Any]) -> "HairStyleParams":
        """Apply bounded relative or absolute edits from an RLVR policy action."""
        cur = self.to_dict()
        bounds = {
            "whorl_x_mm": (-35.0, 35.0),
            "whorl_y_mm": (-25.0, 45.0),
            "crown_loft_bias_mm": (-14.0, 14.0),
            "radial_scale_front": (0.78, 1.18),
            "radial_scale_side": (0.78, 1.18),
            "radial_scale_back": (0.78, 1.18),
            "bangs_depth_offset_mm": (-16.0, 16.0),
            "bangs_tip_z_offset_mm": (-22.0, 22.0),
            "bangs_sweep_bias": (-0.65, 0.65),
            "side_drop_z_offset_mm": (-25.0, 25.0),
            "back_drop_z_offset_mm": (-30.0, 30.0),
            "side_curl_inward_mm": (-10.0, 14.0),
            "back_flare_mm": (-12.0, 18.0),
            "card_width_scale": (0.70, 1.35),
            "ridge_thickness_mm": (2.5, 11.0),
            "layer_radial_spread_mm": (1.5, 11.0),
            "n_macro_front": (8, 18),
            "n_macro_side_each": (4, 10),
            "n_macro_back": (10, 24),
            "n_medium_cards": (12, 42),
            "n_fine_cards": (6, 24),
            "tail_radius_scale": (0.65, 1.35),
            "tail_cards_per_bundle": (4, 14),
        }
        int_keys = {"n_macro_front", "n_macro_side_each", "n_macro_back", "n_medium_cards", "n_fine_cards", "tail_cards_per_bundle"}
        for k, v in delta.items():
            if k.startswith("delta_") and k[6:] in cur:
                base_k = k[6:]
                val = cur[base_k] + float(v)
            elif k in cur:
                base_k = k
                val = float(v)
            else:
                continue
            lo, hi = bounds[base_k]
            val = max(lo, min(hi, val))
            cur[base_k] = int(round(val)) if base_k in int_keys else float(val)
        return HairStyleParams.from_dict(cur)


@dataclass
class HairCardRecord:
    """Explicit 5-param (x, y, z, w, t) curved ribbon card representation (CHARM / HairDeck style)."""

    card_id: int
    tier: str  # "macro", "medium", "fine", "tail"
    zone: str  # "front_bangs", "side_left", "side_right", "back", "tail_N"
    ctrl_xyz: np.ndarray  # (K, 3) centerline points in world meters
    ctrl_width_m: np.ndarray  # (K,) full ribbon width in meters
    ctrl_thick_m: np.ndarray  # (K,) center ridge thickness in meters
    ctrl_normal: np.ndarray  # (K, 3) outward surface normal along spine


# ---------------------------------------------------------------------------
# 2. 2D Feature Extraction (Gabor Flow + Front Bangs Cutout + Occlusion-Aware 3D Carving)
# ---------------------------------------------------------------------------
def compute_2d_orientation_field(rgb: np.ndarray, lineart: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute 2D hair-strand tangent orientation angle theta in [0, pi) and coherence via structure tensor."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    la_inv = 1.0 - (lineart.astype(np.float32) / 255.0)
    # Fuse luminance texture + crisp lineart strokes
    signal = 0.65 * gray + 0.35 * (1.0 - la_inv)
    gx = cv2.Sobel(signal, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(signal, cv2.CV_32F, 0, 1, ksize=3)
    jxx = gaussian_filter(gx * gx, sigma=2.0)
    jyy = gaussian_filter(gy * gy, sigma=2.0)
    jxy = gaussian_filter(gx * gy, sigma=2.0)

    # Gradient orientation is 0.5 * atan2(2*jxy, jxx - jyy); strand tangent is orthogonal (+pi/2)
    grad_ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tang_ang = (grad_ang + 0.5 * math.pi) % math.pi
    lam_diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    lam_sum = jxx + jyy + 1e-6
    coherence = np.clip(lam_diff / lam_sum, 0.0, 1.0)
    # Lineart stroke energy map (for placing Medium/Fine layered cards)
    stroke_energy = gaussian_filter(la_inv, sigma=1.2) * mask.astype(np.float32)
    return {
        "tangent_rad": tang_ang,
        "coherence": coherence * mask.astype(np.float32),
        "stroke_energy": stroke_energy,
    }


def extract_front_bangs_observation(
    pm_front: np.ndarray,
    orient_front: Dict[str, np.ndarray],
    cam_front: Dict[str, Any],
    head_center: np.ndarray,
    skull_rx: float,
    skull_rz: float,
) -> Dict[str, Any]:
    """Extract pixel-accurate front bangs lower fringe z_tip(x), clump peaks, and side-sweep bias.

    Strictly confines face detection & bangs lower-fringe tracing to the cranial face box so
    neck/shoulder skin or long rear hair peeking past the cheeks never drags bangs down to the chest.
    """
    H, W = pm_front.shape
    hair = pm_front == PART_HAIR
    face_raw = (pm_front == PART_FACE_SKIN) | (pm_front == PART_EYE)

    px_hc, py_hc, _ = project_points_ortho(head_center[None, :], cam_front)
    u_hc, v_hc = float(px_hc[0]), float(py_hc[0])
    ppm = float(cam_front["px_per_m"])

    # Restrict face mask to actual head bounding box (prevents neck/collarbone skin from inflating face_x)
    yy_all, xx_all = np.mgrid[0:H, 0:W]
    head_box = (
        (np.abs(xx_all - u_hc) <= 1.12 * skull_rx * ppm)
        & (yy_all >= v_hc - 1.15 * skull_rz * ppm)
        & (yy_all <= v_hc + 1.18 * skull_rz * ppm)
    )
    face = face_raw & head_box

    ys_f, xs_f = np.where(face)
    if len(xs_f) >= 20:
        face_x_lo = float(np.percentile(xs_f, 3))
        face_x_hi = float(np.percentile(xs_f, 97))
        face_y_bot = float(np.percentile(ys_f, 97))
        face_y_top = float(np.percentile(ys_f, 3))
    else:
        face_x_lo = u_hc - 0.85 * skull_rx * ppm
        face_x_hi = u_hc + 0.85 * skull_rx * ppm
        face_y_top = v_hc - 0.50 * skull_rz * ppm
        face_y_bot = v_hc + 0.90 * skull_rz * ppm

    # Strictly clamp forehead bangs tracing to face width (+ small 4 px temple margin, NOT 22%!)
    x_span_lo = max(0, int(round(face_x_lo - 4)))
    x_span_hi = min(W - 1, int(round(face_x_hi + 4)))

    xs_world = []
    zs_tip_world = []
    zs_top_world = []
    v_tip_px = np.full(W, np.nan, dtype=np.float64)
    v_top_px = np.full(W, np.nan, dtype=np.float64)

    c_xyz = np.asarray(cam_front["center_xyz_m"], dtype=np.float64)
    max_bangs_y = int(round(min(H - 1, face_y_bot + 0.08 * skull_rz * ppm)))

    for u in range(x_span_lo, x_span_hi + 1):
        ys_h = np.where(hair[:, u])[0]
        if len(ys_h) == 0:
            continue
        top_y = int(ys_h[0])
        if top_y > v_hc + 0.5 * skull_rz * ppm:
            continue
        last_y = top_y
        for yv in ys_h[1:]:
            if int(yv) - last_y <= 3:
                last_y = int(yv)
            else:
                break
        # Strictly terminate front bangs at the first face/eye pixel below crown in this column!
        ys_fc = np.where(face[:, u])[0]
        if len(ys_fc) > 0:
            below_top = ys_fc[ys_fc > top_y]
            if len(below_top) > 0:
                first_face = int(below_top[0])
                last_y = min(last_y, first_face - 1)
        # Never allow front bangs to plunge below chin (side/chest tendrils are handled separately!)
        last_y = min(last_y, max_bangs_y)
        if last_y < top_y:
            last_y = top_y

        v_top_px[u] = float(top_y)
        v_tip_px[u] = float(last_y)
        xw = c_xyz[0] + (u - 0.5 * W) / ppm
        zw_tip = c_xyz[2] + (0.5 * H - last_y) / ppm
        zw_top = c_xyz[2] + (0.5 * H - top_y) / ppm
        xs_world.append(xw)
        zs_tip_world.append(zw_tip)
        zs_top_world.append(zw_top)

    xs_w = np.asarray(xs_world, dtype=np.float64)
    zt_w = np.asarray(zs_tip_world, dtype=np.float64)
    ztop_w = np.asarray(zs_top_world, dtype=np.float64)

    # Detect local bangs tip peaks (lowest z = longest downward pointed tips)
    peak_xs: List[float] = []
    if len(xs_w) >= 12:
        zt_s = gaussian_filter1d(zt_w, sigma=1.4)
        for i in range(2, len(zt_s) - 2):
            if zt_s[i] <= zt_s[i - 1] and zt_s[i] < zt_s[i + 1]:
                nbr_max = float(np.max(zt_s[max(0, i - 6) : min(len(zt_s), i + 7)]))
                if (nbr_max - zt_s[i]) >= 0.004:
                    peak_xs.append(float(xs_w[i]))

    bangs_mask = np.zeros_like(hair, dtype=bool)
    for u in range(x_span_lo, x_span_hi + 1):
        if np.isfinite(v_tip_px[u]) and np.isfinite(v_top_px[u]):
            y0, y1 = int(v_top_px[u]), int(v_tip_px[u])
            bangs_mask[y0 : y1 + 1, u] = hair[y0 : y1 + 1, u]

    sweep_bias = 0.0
    if np.sum(bangs_mask) >= 30:
        ang = orient_front["tangent_rad"][bangs_mask]
        coh = orient_front["coherence"][bangs_mask]
        dev = ang - 0.5 * math.pi
        w_sum = float(np.sum(coh) + 1e-6)
        sweep_bias = float(np.clip(np.sum(dev * coh) / w_sum, -0.45, 0.45))

    return {
        "xs_world": xs_w,
        "z_tip_world": zt_w,
        "z_top_world": ztop_w,
        "v_tip_px": v_tip_px,
        "peak_xs_world": peak_xs,
        "face_x_bounds_world": (
            c_xyz[0] + (face_x_lo - 0.5 * W) / ppm,
            c_xyz[0] + (face_x_hi - 0.5 * W) / ppm,
        ),
        "face_z_bounds_world": (
            c_xyz[2] + (0.5 * H - face_y_bot) / ppm,
            c_xyz[2] + (0.5 * H - face_y_top) / ppm,
        ),
        "bangs_mask": bangs_mask,
        "sweep_bias": sweep_bias,
    }


def load_2d_hair_observation(dataset_dir: Path, cid: str) -> Dict[str, Any]:
    """Load strictly 2D multi-view observations + skull ellipsoid prior (ZERO 3D GT hair leakage)."""
    cdir = dataset_dir / cid
    cams = json.loads((cdir / "cameras_and_keypoints_2d.json").read_text())
    gtq = json.loads((cdir / "gt_quantization.json").read_text())

    ho = np.asarray(gtq["head_origin_m"], dtype=np.float64)
    hw = float(gtq["head_width_m"])
    hd = float(gtq["skull_depth_m"])
    hh = float(gtq["skull_height_m"])
    head_center = ho + np.array([0.0, 0.5 * hd, 0.55 * hh], dtype=np.float64)
    skull_radii = np.array([0.50 * hw, 0.50 * hd, 0.49 * hh], dtype=np.float64)

    head_obs: Dict[str, Dict[str, Any]] = {}
    full_obs: Dict[str, Dict[str, Any]] = {}
    for vname in VIEWS_5:
        rgb = np.array(Image.open(cdir / f"head_{vname}_rgb.png").convert("RGB"))
        la = np.array(Image.open(cdir / f"head_{vname}_lineart.png").convert("L"))
        pm = _load_mask(cdir / f"head_{vname}_partmask.png")
        hair_m = pm == PART_HAIR
        orient = compute_2d_orientation_field(rgb, la, hair_m)
        head_obs[vname] = {
            "camera": cams["head_views"][vname]["camera"],
            "rgb": rgb,
            "lineart": la,
            "partmask": pm,
            "hair_mask": hair_m,
            "orient": orient,
        }
        pm_full = _load_mask(cdir / f"full_{vname}_partmask.png")
        full_obs[vname] = {
            "camera": cams["full_views"][vname]["camera"],
            "partmask": pm_full,
            "hair_mask": pm_full == PART_HAIR,
        }

    bangs_obs = extract_front_bangs_observation(
        head_obs["front_0deg"]["partmask"],
        head_obs["front_0deg"]["orient"],
        head_obs["front_0deg"]["camera"],
        head_center,
        skull_radii[0],
        skull_radii[2],
    )

    # Determine full 3D hair world Z & XY bounds strictly from 2D full_views hair masks!
    z_min_2d = head_center[2] - 0.16
    z_max_2d = head_center[2] + 0.16
    xy_max_2d = 0.16
    for vname in ("front_0deg", "back_180deg", "left_90deg", "right_270deg"):
        hm = full_obs[vname]["hair_mask"]
        cam = full_obs[vname]["camera"]
        ys, xs = np.where(hm)
        if len(ys) < 15:
            continue
        H_f, W_f = hm.shape
        ppm_f = float(cam["px_per_m"])
        c_f = np.asarray(cam["center_xyz_m"], dtype=np.float64)
        y_lo = float(np.percentile(ys, 0.3))
        y_hi = float(np.percentile(ys, 99.7))
        x_lo = float(np.percentile(xs, 0.3))
        x_hi = float(np.percentile(xs, 99.7))
        z_hi_v = c_f[2] + (0.5 * H_f - y_lo) / ppm_f
        z_lo_v = c_f[2] + (0.5 * H_f - y_hi) / ppm_f
        z_lo_v = max(z_lo_v, head_center[2] - 0.72)
        z_min_2d = min(z_min_2d, z_lo_v)
        z_max_2d = max(z_max_2d, z_hi_v)
        span_x = max(abs(x_lo - 0.5 * W_f), abs(x_hi - 0.5 * W_f)) / ppm_f
        xy_max_2d = max(xy_max_2d, min(span_x, 0.36))

    carved = carve_hair_volume_3d(
        head_obs=head_obs,
        full_obs=full_obs,
        head_center=head_center,
        skull_radii=skull_radii,
        z_min_m=z_min_2d - 0.015,
        z_max_m=z_max_2d + 0.015,
        xy_extent_m=xy_max_2d + 0.025,
    )

    return {
        "character_id": cid,
        "head_origin": ho,
        "head_center": head_center,
        "skull_radii": skull_radii,
        "head_obs": head_obs,
        "full_obs": full_obs,
        "bangs_obs": bangs_obs,
        "carved": carved,
    }


def _extract_back_curtain_surface(
    bc_pts: np.ndarray,
    head_center: np.ndarray,
    n_u: int = 25,
    n_z: int = 48,
) -> Optional[Dict[str, Any]]:
    """Build exact 2D parametric rear-sheet surface (x(u,z), y_outer(u,z), z_bot(u)) for wide long back hair."""
    if len(bc_pts) < 120:
        return None
    z_lo = float(np.percentile(bc_pts[:, 2], 0.8))
    z_hi = float(np.percentile(bc_pts[:, 2], 99.5))
    if (z_hi - z_lo) < 0.07:
        return None
    z_grid = np.linspace(z_lo, z_hi, n_z)
    dz = float(z_grid[1] - z_grid[0])
    u_grid = np.linspace(-1.0, 1.0, n_u)
    du = float(u_grid[1] - u_grid[0])

    x_left = np.full(n_z, np.nan, dtype=np.float64)
    x_right = np.full(n_z, np.nan, dtype=np.float64)
    y_outer = np.full((n_u, n_z), np.nan, dtype=np.float64)

    for zi, zv in enumerate(z_grid):
        m = np.abs(bc_pts[:, 2] - zv) <= 1.45 * dz
        if np.sum(m) < 8:
            continue
        p = bc_pts[m]
        xl = float(np.percentile(p[:, 0], 2.5))
        xr = float(np.percentile(p[:, 0], 97.5))
        if (xr - xl) < 0.04:
            continue
        x_left[zi] = xl
        x_right[zi] = xr
        u_p = 2.0 * (p[:, 0] - xl) / max(xr - xl, 1e-4) - 1.0
        for ui, uv in enumerate(u_grid):
            mu = np.abs(u_p - uv) <= 1.35 * du
            if np.any(mu):
                # 70th percentile of rear Y sits cleanly on the true outer rear hair sheet!
                y_outer[ui, zi] = float(np.percentile(p[mu, 1], 70.0))

    good_z = np.isfinite(x_left) & np.isfinite(x_right)
    if np.sum(good_z) < 4:
        return None
    x_left = np.interp(z_grid, z_grid[good_z], x_left[good_z])
    x_right = np.interp(z_grid, z_grid[good_z], x_right[good_z])
    x_left = gaussian_filter1d(x_left, sigma=2.4, mode="nearest")
    x_right = gaussian_filter1d(x_right, sigma=2.4, mode="nearest")

    # Compute exact z_bot(u) BEFORE interpolating y_outer downward so uneven hems stay exact!
    z_bot_u = np.full(n_u, z_lo, dtype=np.float64)
    for ui in range(n_u):
        gz = np.isfinite(y_outer[ui])
        if np.any(gz):
            z_bot_u[ui] = float(z_grid[np.where(gz)[0][0]])
            y_outer[ui] = np.interp(z_grid, z_grid[gz], y_outer[ui, gz])
        else:
            y_outer[ui] = head_center[1] + 0.11
    z_bot_u = gaussian_filter1d(z_bot_u, sigma=1.1, mode="nearest")
    y_outer = gaussian_filter1d(y_outer, sigma=1.1, axis=0, mode="nearest")
    y_outer = gaussian_filter1d(y_outer, sigma=1.6, axis=1, mode="nearest")

    return {
        "u_grid": u_grid,
        "z_grid": z_grid,
        "x_left": x_left,
        "x_right": x_right,
        "y_outer": y_outer,
        "z_bot_u": z_bot_u,
        "z_lo": z_lo,
        "z_hi": z_hi,
    }


def carve_hair_volume_3d(
    head_obs: Dict[str, Dict[str, Any]],
    full_obs: Dict[str, Dict[str, Any]],
    head_center: np.ndarray,
    skull_radii: np.ndarray,
    z_min_m: float,
    z_max_m: float,
    xy_extent_m: float,
) -> Dict[str, Any]:
    """Occlusion-consistent 3D hair shell carving + topological Wide-Back-Curtain vs Compact-Tail decomposition."""
    nx, ny, nz = 80, 80, 100
    xs = np.linspace(head_center[0] - xy_extent_m, head_center[0] + xy_extent_m, nx)
    ys = np.linspace(head_center[1] - 0.19, head_center[1] + max(0.26, xy_extent_m * 0.98), ny)
    zs = np.linspace(z_min_m, z_max_m, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    rx, ry, rz = skull_radii
    rel_x = (pts[:, 0] - head_center[0]) / max(rx * 0.91, 1e-4)
    rel_y = (pts[:, 1] - head_center[1]) / max(ry * 0.91, 1e-4)
    rel_z = (pts[:, 2] - head_center[2]) / max(rz * 0.92, 1e-4)
    inside_skull = (rel_x ** 2 + rel_y ** 2 + rel_z ** 2) < 0.89 ** 2

    in_front_face = (
        (pts[:, 1] < head_center[1] - 0.12 * ry)
        & (pts[:, 2] < head_center[2] + 0.20 * rz)
        & (pts[:, 2] > head_center[2] - 1.25 * rz)
        & (np.abs(pts[:, 0] - head_center[0]) < 0.82 * rx)
    )

    k3 = np.ones((3, 3), np.uint8)
    view_hair: Dict[str, np.ndarray] = {}
    view_nonbg: Dict[str, np.ndarray] = {}

    for vname in VIEWS_5:
        hm_h = cv2.dilate(head_obs[vname]["hair_mask"].astype(np.uint8), k3, iterations=1) > 0
        nonbg_h = cv2.dilate((head_obs[vname]["partmask"] != PART_BG).astype(np.uint8), k3, iterations=1) > 0
        hm_f = cv2.dilate(full_obs[vname]["hair_mask"].astype(np.uint8), k3, iterations=1) > 0
        nonbg_f = cv2.dilate((full_obs[vname]["partmask"] != PART_BG).astype(np.uint8), k3, iterations=1) > 0

        hcam = head_obs[vname]["camera"]
        Wh, Hh = int(hcam["width_px"]), int(hcam["height_px"])
        uh, vh, _ = project_points_ortho(pts, hcam)
        ui_h = np.round(uh).astype(np.int32)
        vi_h = np.round(vh).astype(np.int32)
        in_h = (ui_h >= 2) & (ui_h < Wh - 2) & (vi_h >= 2) & (vi_h < Hh - 2)

        fcam = full_obs[vname]["camera"]
        Wf, Hf = int(fcam["width_px"]), int(fcam["height_px"])
        uf, vf, _ = project_points_ortho(pts, fcam)
        ui_f = np.round(uf).astype(np.int32)
        vi_f = np.round(vf).astype(np.int32)
        in_f = (ui_f >= 0) & (ui_f < Wf) & (vi_f >= 0) & (vi_f < Hf)

        is_h = np.zeros(len(pts), dtype=bool)
        is_nb = np.zeros(len(pts), dtype=bool)
        if np.any(in_h):
            is_h[in_h] = hm_h[vi_h[in_h], ui_h[in_h]]
            is_nb[in_h] = nonbg_h[vi_h[in_h], ui_h[in_h]]
        use_f = (~in_h) & in_f
        if np.any(use_f):
            is_h[use_f] = hm_f[vi_f[use_f], ui_f[use_f]]
            is_nb[use_f] = nonbg_f[vi_f[use_f], ui_f[use_f]]
        view_hair[vname] = is_h
        view_nonbg[vname] = is_nb

    dy_rel = pts[:, 1] - head_center[1]
    dx_rel = pts[:, 0] - head_center[0]
    dz_rel = pts[:, 2] - head_center[2]

    in_head_band = dz_rel >= -0.75 * rz
    left_ok = view_hair["left_90deg"] | (in_head_band & (dx_rel < -0.01) & view_nonbg["left_90deg"])
    right_ok = view_hair["right_270deg"] | (in_head_band & (dx_rel > 0.01) & view_nonbg["right_270deg"])
    side_ok = np.where(
        in_head_band,
        left_ok & right_ok,
        (view_hair["left_90deg"] | view_hair["right_270deg"])
        & (view_hair["left_90deg"] | view_nonbg["left_90deg"])
        & (view_hair["right_270deg"] | view_nonbg["right_270deg"]),
    )
    side_strict_below = view_hair["left_90deg"] & view_hair["right_270deg"]
    side_ok = np.where(in_head_band, side_ok, np.where(np.abs(dx_rel) < 0.095, side_strict_below, side_ok))

    back_ok = np.where(dy_rel >= -0.01, view_hair["back_180deg"], view_hair["back_180deg"] | view_nonbg["back_180deg"])
    front_ok = np.where(
        dy_rel <= 0.01,
        view_hair["front_0deg"],
        view_hair["front_0deg"] | (view_nonbg["front_0deg"] & view_hair["back_180deg"]),
    )
    oblique_ok = np.where(
        dy_rel <= 0.01,
        view_hair["oblique_30deg"],
        view_hair["oblique_30deg"] | (view_nonbg["oblique_30deg"] & view_hair["back_180deg"]),
    )

    hair_votes = (
        view_hair["front_0deg"].astype(np.int16)
        + view_hair["left_90deg"].astype(np.int16)
        + view_hair["back_180deg"].astype(np.int16)
        + view_hair["right_270deg"].astype(np.int16)
        + view_hair["oblique_30deg"].astype(np.int16)
    )

    consistent = (~inside_skull) & side_ok & back_ok & front_ok & oblique_ok & (hair_votes >= 2)
    consistent &= ~(in_front_face & (~view_hair["front_0deg"]))

    # Prune far front-lateral visual-hull ghost corners while preserving genuine chest-framing tendrils (|dx| <= 1.32*rx)
    front_lateral_ghost = (dz_rel < -1.05 * rz) & (dy_rel < -0.045) & (np.abs(dx_rel) > 1.32 * rx) & (hair_votes < 5)
    consistent &= ~front_lateral_ghost

    occ_grid = consistent.reshape(nx, ny, nz)

    # Carve out realistic neck & upper torso core so rear hair hangs BEHIND the back, never inside torso
    neck_core = (
        (Z < head_center[2] - 0.80 * rz)
        & (Z >= head_center[2] - 1.35 * rz)
        & (((X - head_center[0]) / 0.055) ** 2 + ((Y - (head_center[1] + 0.015)) / 0.055) ** 2 < 1.0)
    )
    torso_core = (
        (Z < head_center[2] - 1.30 * rz)
        & (((X - head_center[0]) / 0.145) ** 2 + ((Y - (head_center[1] + 0.015)) / 0.088) ** 2 < 1.0)
    )
    occ_grid &= ~(neck_core | torso_core)

    eroded = binary_erosion(occ_grid, iterations=1)
    shell_mask = occ_grid & (~eroded)
    shell_pts = np.stack([X[shell_mask], Y[shell_mask], Z[shell_mask]], axis=1)

    dx_g = X - head_center[0]
    dy_g = Y - head_center[1]
    dz_g = Z - head_center[2]
    r_xy_g = np.sqrt(dx_g ** 2 + dy_g ** 2)

    dx_v = float(xs[1] - xs[0])
    dy_v = float(ys[1] - ys[0])
    dz_v = float(zs[1] - zs[0])
    vox_size = (dx_v * dy_v * dz_v) ** (1.0 / 3.0)

    # ------------------------------------------------------------------
    # Topological Exterior Decomposition (26-connected + 1-voxel bridging):
    #   1) Skull Cap: extends cleanly to chin level (-1.25*rz) so short bobs stay 100% unified!
    #   2) Wide Back Curtain: continuous wide rear sheet (long straight / flared hair) -> surface-traced!
    #   3) Compact Appendages: ponytail / rat-tail / twin-tail / chest tendrils -> unbroken skeleton bundles!
    # ------------------------------------------------------------------
    in_skull_cap = (
        (dz_g >= -1.25 * rz)
        & (dz_g <= 1.28 * rz)
        & (r_xy_g <= max(rx, ry) * 1.44)
        & (dy_g <= ry * 1.46)
    )
    occ_ext = occ_grid & (~in_skull_cap)
    # 1-voxel morphological bridging during labeling keeps ultra-slender rat-tails & ponytails unbroken!
    occ_ext_bridged = binary_dilation(occ_ext, structure=np.ones((3, 3, 3), dtype=bool), iterations=1)
    lbl_bridged, n_lbl = nd_label(occ_ext_bridged, structure=np.ones((3, 3, 3), dtype=np.int32))
    lbl = np.where(occ_ext, lbl_bridged, 0)

    back_curtain_voxels = np.zeros_like(occ_grid, dtype=bool)
    appendage_voxels = np.zeros_like(occ_grid, dtype=bool)
    comp_candidates: List[Tuple[int, int]] = []

    for li in range(1, n_lbl + 1):
        comp = lbl == li
        cnt = int(np.sum(comp))
        if cnt < 45:
            continue
        cpts = np.stack([X[comp], Y[comp], Z[comp]], axis=1)
        x_lo_c, x_hi_c = float(np.percentile(cpts[:, 0], 3)), float(np.percentile(cpts[:, 0], 97))
        x_span_c = x_hi_c - x_lo_c
        z_span_c = float(cpts[:, 2].max() - cpts[:, 2].min())
        mean_y_c = float(cpts[:, 1].mean())
        is_wide_curtain = (
            (mean_y_c > head_center[1] + 0.010)
            & (x_span_c > 1.45 * rx)
            & (x_lo_c < head_center[0] - 0.35 * rx)
            & (x_hi_c > head_center[0] + 0.35 * rx)
            & (z_span_c >= 0.07)
        )
        if is_wide_curtain:
            back_curtain_voxels |= comp
        else:
            comp_candidates.append((cnt, li))

    comp_candidates.sort(reverse=True)
    appendages: List[Dict[str, Any]] = []

    cap_mask = occ_grid & in_skull_cap
    cap_pts = np.stack([X[cap_mask], Y[cap_mask], Z[cap_mask]], axis=1) if np.any(cap_mask) else shell_pts
    cap_tree = cKDTree(cap_pts) if len(cap_pts) > 10 else None

    for _, li in comp_candidates[:4]:
        comp = lbl == li
        n_vox = int(np.sum(comp))
        cpts = np.stack([X[comp], Y[comp], Z[comp]], axis=1)
        span_m = float(np.linalg.norm(cpts.max(0) - cpts.min(0)))
        if span_m < 0.075:
            continue
        appendage_voxels |= comp

        # Anchor root directly ON the skull-cap surface so tails & rat-tails connect seamlessly with zero gap!
        if cap_tree is not None:
            d_cap, idx_cap = cap_tree.query(cpts, k=1)
            nearest_idx = np.argsort(d_cap)[: min(12, len(cpts))]
            root_anchor = cap_pts[idx_cap[nearest_idx]].mean(axis=0)
        else:
            d_skull = np.linalg.norm(cpts - head_center[None, :], axis=1)
            root_anchor = cpts[int(np.argmin(d_skull))].copy()


        d_from_root = np.linalg.norm(cpts - root_anchor[None, :], axis=1)
        n_knots = int(np.clip(round(span_m / 0.032), 6, 15))
        d_edges = np.quantile(d_from_root, np.linspace(0.0, 1.0, n_knots))
        knots = [root_anchor]
        radii = []
        for ki in range(n_knots - 1):
            m_bin = (d_from_root >= d_edges[ki]) & (d_from_root <= d_edges[ki + 1] + 1e-6)
            if np.sum(m_bin) >= 3:
                bpts = cpts[m_bin]
                ctr = bpts.mean(axis=0)
                # Use median (50th percentile) cross-section radius capped at 22 mm -> accurate slender tails!
                rad = float(np.clip(np.percentile(np.linalg.norm(bpts - ctr[None, :], axis=1), 50), 0.005, 0.022))
                knots.append(ctr)
                radii.append(rad)
        if len(knots) < 4:
            continue
        knots_arr = np.asarray(knots, dtype=np.float64)
        if len(knots_arr) >= 5:
            sm = knots_arr.copy()
            for d_i in range(3):
                sm[1:-1, d_i] = gaussian_filter1d(knots_arr[:, d_i], sigma=0.9)[1:-1]
            knots_arr = sm
        radii_arr = np.asarray([min(radii[0] * 0.72, 0.014)] + radii, dtype=np.float64)[: len(knots_arr)]
        if len(radii_arr) < len(knots_arr):
            radii_arr = np.pad(radii_arr, (0, len(knots_arr) - len(radii_arr)), mode="edge")
        radii_arr[-1] = min(radii_arr[-1], 0.0035)
        appendages.append(
            {
                "n_voxels": n_vox,
                "span_m": round(span_m, 4),
                "median_radius_m": round(float(np.median(radii_arr)), 4),
                "knots_xyz": knots_arr,
                "radii_m": radii_arr,
            }
        )

    # Extract parametric Back Curtain Surface if wide long back hair exists (include nape overlap above -0.82*rz!)
    back_curtain: Optional[Dict[str, Any]] = None
    if np.sum(back_curtain_voxels) >= 120:
        # Include rear skull-cap overlap down from z = head_center[2] + 0.10*rz so transition from crown to curtain is seamless
        bc_full_mask = back_curtain_voxels | (cap_mask & (dy_g > 0.015) & (dz_g <= 0.15 * rz))
        bc_pts = np.stack([X[bc_full_mask], Y[bc_full_mask], Z[bc_full_mask]], axis=1)
        back_curtain = _extract_back_curtain_surface(bc_pts, head_center)

    # Core cap shell (strictly excludes appendages AND lower back curtain so side cards never bleed to waist!)
    core_cap_mask = occ_grid & (~appendage_voxels) & (~back_curtain_voxels)
    core_cap_shell = core_cap_mask & (~binary_erosion(core_cap_mask, iterations=1))
    core_pts = np.stack([X[core_cap_shell], Y[core_cap_shell], Z[core_cap_shell]], axis=1)
    if len(core_pts) < 50:
        core_pts = shell_pts

    # Build azimuthal radial surface table R_outer(az, z) & zone-isolated z_bot(az)
    n_az = 72
    az_edges = np.linspace(-math.pi, math.pi, n_az + 1)
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])
    n_z = 56
    z_grid = np.linspace(z_min_m, z_max_m, n_z)

    c_dx = core_pts[:, 0] - head_center[0]
    c_dy = core_pts[:, 1] - head_center[1]
    c_az = np.arctan2(c_dx, -c_dy)
    c_rxy = np.sqrt(c_dx ** 2 + c_dy ** 2)

    R_outer = np.full((n_az, n_z), np.nan, dtype=np.float64)
    z_bot_az = np.full(n_az, head_center[2] - 0.075, dtype=np.float64)
    z_top_az = np.full(n_az, head_center[2] + rz * 1.08, dtype=np.float64)

    dz_step = float(z_grid[1] - z_grid[0])
    for ai in range(n_az):
        a0, a1 = az_edges[ai], az_edges[ai + 1]
        in_a = (c_az >= a0) & (c_az < a1)
        if np.sum(in_a) < 3:
            continue
        za = core_pts[in_a, 2]
        ra = c_rxy[in_a]
        z_bot_az[ai] = float(np.percentile(za, 2.0))
        z_top_az[ai] = float(np.percentile(za, 99.0))
        for zi, zv in enumerate(z_grid):
            in_z = np.abs(za - zv) <= 1.3 * dz_step
            if np.any(in_z):
                R_outer[ai, zi] = float(np.percentile(ra[in_z], 76.0))

    # Mild local smoothing without bleeding across large side/back discontinuities
    z_bot_az = gaussian_filter1d(z_bot_az, sigma=0.65, mode="wrap")
    z_top_az = gaussian_filter1d(z_top_az, sigma=1.0, mode="wrap")
    crown_z_m = float(np.percentile(core_pts[:, 2], 99.2)) if len(core_pts) else float(head_center[2] + rz * 1.10)

    for ai in range(n_az):
        row = R_outer[ai]
        good = np.isfinite(row)
        if np.sum(good) >= 2:
            R_outer[ai] = np.interp(z_grid, z_grid[good], row[good])
        elif np.sum(good) == 1:
            R_outer[ai] = row[good][0]
        else:
            az_v = az_centers[ai]
            r_sk = math.sqrt((rx * math.sin(az_v)) ** 2 + (ry * math.cos(az_v)) ** 2)
            R_outer[ai] = r_sk + 0.010

    R_outer = gaussian_filter1d(R_outer, sigma=0.9, axis=0, mode="wrap")
    R_outer = gaussian_filter1d(R_outer, sigma=1.0, axis=1, mode="nearest")

    return {
        "occ_grid_shape": (nx, ny, nz),
        "n_hair_voxels": int(np.sum(occ_grid)),
        "n_core_shell_pts": int(len(core_pts)),
        "vox_size_m": vox_size,
        "crown_z_m": crown_z_m,
        "az_centers": az_centers,
        "z_grid": z_grid,
        "R_outer": R_outer,
        "z_bot_az": z_bot_az,
        "z_top_az": z_top_az,
        "back_curtain": back_curtain,
        "appendages": appendages,
        "core_pts": core_pts,
    }



# ---------------------------------------------------------------------------
# 3. 5-Param (x, y, z, w, t) Arched-V Blade Ribbon Mesh Builder
# ---------------------------------------------------------------------------
def build_blade_ribbon_mesh(
    ctrl_xyz: np.ndarray,
    ctrl_w: np.ndarray,
    ctrl_t: np.ndarray,
    ctrl_n: np.ndarray,
    closed_diamond: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a crisp manifold anime hair card from K centerline control points (x,y,z,w,t).

    Cross-section at each station k:
      - If closed_diamond=True: 4-vertex closed diamond tube (left, outer_ridge, right, inner_spine)
        converging cleanly to a single point at root (optional) and sharp blade tip at k=K-1.
        Gives authentic anime blade silhouette + sharp central specular ridge (dihedral ~35-55 deg)
        and clean outward normals from every viewing angle (zero backface holes!).
      - If closed_diamond=False: 3-vertex open arched-V ribbon (left, outer_ridge, right).
    """
    K = len(ctrl_xyz)
    assert K >= 4
    # Compute smooth Frenet-like frame anchored to outward normal ctrl_n
    tang = np.zeros_like(ctrl_xyz)
    tang[0] = ctrl_xyz[1] - ctrl_xyz[0]
    tang[-1] = ctrl_xyz[-1] - ctrl_xyz[-2]
    tang[1:-1] = ctrl_xyz[2:] - ctrl_xyz[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)

    nrm = ctrl_n.copy()
    # Orthogonalize normal against tangent
    nrm = nrm - np.sum(nrm * tang, axis=1, keepdims=True) * tang
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    # Handle degenerate tangent || normal
    bad = n_len[:, 0] < 1e-6
    if np.any(bad):
        nrm[bad] = np.array([0.0, -1.0, 0.0])
        nrm[bad] -= np.sum(nrm[bad] * tang[bad], axis=1, keepdims=True) * tang[bad]
        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm /= np.maximum(n_len, 1e-9)

    side = np.cross(nrm, tang)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)

    if closed_diamond:
        # 4 ring vertices per station k = 0..K-2, plus 1 sharp tip apex vertex at k = K-1 and 1 root apex
        verts_list: List[np.ndarray] = []
        # Root cap apex (index 0)
        root_apex = ctrl_xyz[0] - tang[0] * 0.002
        verts_list.append(root_apex)

        n_rings = K - 1
        for k in range(n_rings):
            p = ctrl_xyz[k]
            hw = 0.5 * ctrl_w[k]
            ht_out = 0.68 * ctrl_t[k]
            ht_in = 0.32 * ctrl_t[k]
            # Order CCW looking from root toward tip along +tang -> outward normals!
            v_left = p - side[k] * hw
            v_out = p + nrm[k] * ht_out
            v_right = p + side[k] * hw
            v_in = p - nrm[k] * ht_in
            verts_list.extend([v_left, v_out, v_right, v_in])

        # Sharp pointed tip apex (last vertex)
        tip_idx = 1 + 4 * n_rings
        verts_list.append(ctrl_xyz[-1])
        V = np.asarray(verts_list, dtype=np.float64)

        faces: List[List[int]] = []
        # Root cap fan
        for j in range(4):
            jn = (j + 1) % 4
            faces.append([0, 1 + jn, 1 + j])
        # Ring quads -> tris
        for k in range(n_rings - 1):
            b0 = 1 + 4 * k
            b1 = 1 + 4 * (k + 1)
            for j in range(4):
                jn = (j + 1) % 4
                faces.append([b0 + j, b0 + jn, b1 + jn])
                faces.append([b0 + j, b1 + jn, b1 + j])
        # Tip cap fan
        b_last = 1 + 4 * (n_rings - 1)
        for j in range(4):
            jn = (j + 1) % 4
            faces.append([b_last + j, b_last + jn, tip_idx])
        F = np.asarray(faces, dtype=np.int32)
        # Ensure outward orientation (positive signed volume)
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        svol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        if svol < 0:
            F = F[:, [0, 2, 1]]
        return V, F

    # Open 3-vertex arched-V ribbon
    V = np.zeros((K * 3, 3), dtype=np.float64)
    for k in range(K):
        p = ctrl_xyz[k]
        hw = 0.5 * ctrl_w[k]
        ht = ctrl_t[k]
        V[3 * k + 0] = p - side[k] * hw
        V[3 * k + 1] = p + nrm[k] * ht
        V[3 * k + 2] = p + side[k] * hw
    quads = []
    for k in range(K - 1):
        b0, b1 = 3 * k, 3 * (k + 1)
        quads.append([b0 + 0, b0 + 1, b1 + 1, b1 + 0])
        quads.append([b0 + 1, b0 + 2, b1 + 2, b1 + 1])
    return V, quads_to_tris(np.asarray(quads, dtype=np.int32))


# ---------------------------------------------------------------------------
# 4. Whorl-Anchored Multi-Scale HairCardSet Synthesizer
# ---------------------------------------------------------------------------
def _interp_radial_surface(carved: Dict[str, Any], az: float, z: float) -> float:
    """Bilinear lookup of carved R_outer(az, z) with periodic azimuth."""
    az_w = ((az + math.pi) % (2.0 * math.pi)) - math.pi
    az_c = carved["az_centers"]
    z_g = carved["z_grid"]
    R = carved["R_outer"]
    n_az = len(az_c)
    step_a = 2.0 * math.pi / n_az
    fa = (az_w - az_c[0]) / step_a
    i0 = int(math.floor(fa)) % n_az
    i1 = (i0 + 1) % n_az
    wa = fa - math.floor(fa)

    # Interpolate along z
    r0 = float(np.interp(z, z_g, R[i0]))
    r1 = float(np.interp(z, z_g, R[i1]))
    return (1.0 - wa) * r0 + wa * r1


def _interp_az_1d(carved: Dict[str, Any], arr: np.ndarray, az: float) -> float:
    az_w = ((az + math.pi) % (2.0 * math.pi)) - math.pi
    az_c = carved["az_centers"]
    n_az = len(az_c)
    step_a = 2.0 * math.pi / n_az
    fa = (az_w - az_c[0]) / step_a
    i0 = int(math.floor(fa)) % n_az
    i1 = (i0 + 1) % n_az
    wa = fa - math.floor(fa)
    return float((1.0 - wa) * arr[i0] + wa * arr[i1])


def _skull_surface_r_at_az_z(skull_radii: np.ndarray, head_center: np.ndarray, az: float, z: float) -> float:
    rx, ry, rz = skull_radii
    nz_s = (z - head_center[2]) / max(rz, 1e-4)
    if abs(nz_s) >= 0.995:
        return 0.008
    scale_xy = math.sqrt(max(1.0 - nz_s * nz_s, 0.0))
    # Ellipsoid horizontal radius at azimuth az (az=0 is -Y, az=pi/2 is +X)
    denom = math.sqrt((math.sin(az) / max(rx, 1e-4)) ** 2 + (math.cos(az) / max(ry, 1e-4)) ** 2)
    return scale_xy / max(denom, 1e-6)


def _trace_whorl_to_tip_card(
    obs: Dict[str, Any],
    params: HairStyleParams,
    az_root: float,
    az_tip: float,
    z_tip: float,
    width_m: float,
    thick_m: float,
    radial_offset_m: float,
    radial_zone_scale: float,
    curl_inward_m: float,
    flare_out_m: float,
    zone: str,
    tier: str,
    card_id: int,
    n_stations: int = 11,
) -> HairCardRecord:
    """Trace one smooth 3D whorl-to-tip lock hugging the carved surface & clearing the skull."""
    hc = obs["head_center"]
    sk_r = obs["skull_radii"]
    carved = obs["carved"]

    crown_z = carved["crown_z_m"] + params.crown_loft_bias_mm * 0.001
    whorl = np.array(
        [
            hc[0] + params.whorl_x_mm * 0.001,
            hc[1] + params.whorl_y_mm * 0.001,
            crown_z,
        ],
        dtype=np.float64,
    )

    # Ensure tip is genuinely below crown
    z_tip_clamped = min(z_tip, crown_z - 0.035)
    # Compute smooth vertical arc parameter s in [0, 1]
    # Crown dome arcs smoothly outward from whorl over top of head (s in 0..0.28), then flows down along R_outer
    s_arr = np.linspace(0.0, 1.0, n_stations)
    xyz = np.zeros((n_stations, 3), dtype=np.float64)
    nrm = np.zeros((n_stations, 3), dtype=np.float64)

    # Shortest angular delta from az_root to az_tip
    d_az = ((az_tip - az_root + math.pi) % (2.0 * math.pi)) - math.pi

    for k, s in enumerate(s_arr):
        # Smooth cubic ease for azimuth sweep
        az_k = az_root + d_az * (s ** 1.35)
        # Crown-to-tip height curve: gentler drop near crown dome so card arches smoothly over skull top!
        z_curve = crown_z - (crown_z - z_tip_clamped) * (0.35 * s + 0.65 * (s ** 1.45))

        # Target outer surface radius from 3D multi-view carving
        r_carved = _interp_radial_surface(carved, az_k, z_curve) * radial_zone_scale
        # Minimum skull clearance radius so no card ever clips into head/face!
        r_skull = _skull_surface_r_at_az_z(sk_r, hc, az_k, z_curve)
        min_clear = 0.0045 if zone == "front_bangs" else 0.0035
        r_safe = max(r_carved, r_skull + min_clear)

        # Near whorl (s -> 0), converge smoothly from r_whorl (~6-12 mm from whorl) out onto the dome
        dome_blend = math.sin(min(1.0, s / 0.24) * 0.5 * math.pi)
        r_target = r_safe * dome_blend + radial_offset_m * dome_blend

        # Apply subtle inward tip curl (内巻き) or outward flare near lower third (s > 0.65)
        tip_t = max(0.0, (s - 0.58) / 0.42) ** 1.6
        r_target = max(0.008, r_target - curl_inward_m * tip_t + flare_out_m * tip_t)

        # Extra front-bangs depth adjustment (along -Y)
        if zone == "front_bangs":
            r_target = max(r_skull + 0.004, r_target + params.bangs_depth_offset_mm * 0.001 * dome_blend)

        # Blend origin from whorl XY into head-center cylindrical frame
        cx = hc[0] * dome_blend + whorl[0] * (1.0 - dome_blend)
        cy = hc[1] * dome_blend + whorl[1] * (1.0 - dome_blend)
        px = cx + r_target * math.sin(az_k)
        py = cy - r_target * math.cos(az_k)

        # Enforce exact skull surface clearance at top dome too (avoid sinking into crown)
        dx_s = (px - hc[0]) / max(sk_r[0], 1e-4)
        dy_s = (py - hc[1]) / max(sk_r[1], 1e-4)
        dz_s = (z_curve - hc[2]) / max(sk_r[2], 1e-4)
        ell = math.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s)
        min_ell = 1.035 + max(0.0, radial_offset_m) / max(sk_r[2], 1e-4)
        if ell < min_ell and ell > 1e-6:
            scale_push = min_ell / ell
            px = hc[0] + (px - hc[0]) * scale_push
            py = hc[1] + (py - hc[1]) * scale_push
            z_curve = hc[2] + (z_curve - hc[2]) * scale_push

        xyz[k] = [px, py, z_curve]
        # Outward radial/spherical normal
        nv = np.array([math.sin(az_k) * dome_blend, -math.cos(az_k) * dome_blend, (1.0 - dome_blend) * 0.9 + 0.15 * max(0.0, (z_curve - hc[2]) / max(sk_r[2], 1e-4))])
        nv /= max(np.linalg.norm(nv), 1e-8)
        nrm[k] = nv

    # Width & thickness profiles along s: narrow at whorl, full body in middle, crisp blade point at tip!
    w_prof = width_m * (0.28 + 0.72 * np.sin(np.clip(s_arr / 0.35, 0.0, 1.0) * 0.5 * math.pi))
    s_tip_w = np.maximum(0.0, (s_arr - 0.62) / 0.38)
    tip_taper = np.where(s_arr < 0.62, 1.0, np.maximum(0.04, 1.0 - (s_tip_w ** 1.35)))
    w_prof = w_prof * tip_taper
    w_prof[-1] = width_m * 0.03

    t_prof = thick_m * (0.45 + 0.55 * np.sin(np.clip(s_arr / 0.30, 0.0, 1.0) * 0.5 * math.pi))
    s_tip_t = np.maximum(0.0, (s_arr - 0.55) / 0.45)
    t_prof = t_prof * np.where(s_arr < 0.55, 1.0, np.maximum(0.08, 1.0 - (s_tip_t ** 1.25)))

    return HairCardRecord(
        card_id=card_id,
        tier=tier,
        zone=zone,
        ctrl_xyz=xyz,
        ctrl_width_m=w_prof,
        ctrl_thick_m=t_prof,
        ctrl_normal=nrm,
    )


def _trace_whorl_to_back_curtain_card(
    obs: Dict[str, Any],
    params: HairStyleParams,
    u_frac: float,
    az_crown: float,
    z_tip: float,
    width_m: float,
    thick_m: float,
    radial_offset_m: float,
    zone: str,
    tier: str,
    card_id: int,
    n_stations: int = 16,
) -> HairCardRecord:
    """Trace a whorl-to-hem card that arcs over the crown and smoothly hugs a wide carved back-hair sheet."""
    hc = obs["head_center"]
    sk_r = obs["skull_radii"]
    carved = obs["carved"]
    bc = carved["back_curtain"]
    assert bc is not None

    crown_z = carved["crown_z_m"] + params.crown_loft_bias_mm * 0.001
    whorl = np.array(
        [hc[0] + params.whorl_x_mm * 0.001, hc[1] + params.whorl_y_mm * 0.001, crown_z],
        dtype=np.float64,
    )
    z_tip_clamped = min(z_tip, crown_z - 0.06)
    s_arr = np.linspace(0.0, 1.0, n_stations)
    xyz = np.zeros((n_stations, 3), dtype=np.float64)
    nrm = np.zeros((n_stations, 3), dtype=np.float64)
    w_local = np.full(n_stations, width_m, dtype=np.float64)

    u_grid = bc["u_grid"]
    z_grid = bc["z_grid"]
    x_left = bc["x_left"]
    x_right = bc["x_right"]
    y_outer = bc["y_outer"]
    z_blend_hi = hc[2] + 0.08 * sk_r[2]
    z_blend_lo = hc[2] - 0.72 * sk_r[2]

    # Bilinear lookup helper for y_outer(u, z)
    fu = (u_frac - u_grid[0]) / max(u_grid[-1] - u_grid[0], 1e-6) * (len(u_grid) - 1)
    iu0 = int(np.clip(math.floor(fu), 0, len(u_grid) - 2))
    iu1 = iu0 + 1
    wu = float(np.clip(fu - iu0, 0.0, 1.0))
    n_bk = max(int(params.n_macro_back), 10)

    for k, s in enumerate(s_arr):
        z_curve = crown_z - (crown_z - z_tip_clamped) * (0.28 * s + 0.72 * (s ** 1.25))

        # 1) Crown dome position from spherical-cylindrical skull shell
        r_carved = _interp_radial_surface(carved, az_crown, z_curve) * params.radial_scale_back
        r_skull = _skull_surface_r_at_az_z(sk_r, hc, az_crown, z_curve)
        r_safe = max(r_carved, r_skull + 0.004)
        dome_blend = math.sin(min(1.0, s / 0.22) * 0.5 * math.pi)
        r_crown = r_safe * dome_blend + radial_offset_m * dome_blend
        cx = hc[0] * dome_blend + whorl[0] * (1.0 - dome_blend)
        cy = hc[1] * dome_blend + whorl[1] * (1.0 - dome_blend)
        px_dom = cx + r_crown * math.sin(az_crown)
        py_dom = cy - r_crown * math.cos(az_crown)

        # 2) Carved back-curtain surface position (x(u, z), y_outer(u, z))
        xl_z = float(np.interp(z_curve, z_grid, x_left))
        xr_z = float(np.interp(z_curve, z_grid, x_right))
        px_bc = xl_z + 0.5 * (u_frac + 1.0) * (xr_z - xl_z)
        y0 = float(np.interp(z_curve, z_grid, y_outer[iu0]))
        y1 = float(np.interp(z_curve, z_grid, y_outer[iu1]))
        py_bc = (1.0 - wu) * y0 + wu * y1 + radial_offset_m + params.back_flare_mm * 0.001 * (max(0.0, (s - 0.5) / 0.5) ** 1.4)

        # Smooth transition from crown dome (above z_blend_hi) into true carved back sheet (below z_blend_lo)
        t_bc = float(np.clip((z_blend_hi - z_curve) / max(z_blend_hi - z_blend_lo, 1e-4), 0.0, 1.0))
        t_bc = t_bc * t_bc * (3.0 - 2.0 * t_bc)
        px = (1.0 - t_bc) * px_dom + t_bc * px_bc
        py = (1.0 - t_bc) * py_dom + t_bc * py_bc

        # Skull clearance over top/back of head
        dx_s = (px - hc[0]) / max(sk_r[0], 1e-4)
        dy_s = (py - hc[1]) / max(sk_r[1], 1e-4)
        dz_s = (z_curve - hc[2]) / max(sk_r[2], 1e-4)
        ell = math.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s)
        min_ell = 1.035 + max(0.0, radial_offset_m) / max(sk_r[2], 1e-4)
        if ell < min_ell and ell > 1e-6:
            scale_push = min_ell / ell
            px = hc[0] + (px - hc[0]) * scale_push
            py = hc[1] + (py - hc[1]) * scale_push
            z_curve = hc[2] + (z_curve - hc[2]) * scale_push

        xyz[k] = [px, py, z_curve]

        # Local sheet width adapts cleanly to flared back-curtain span (capped <= 34 mm!)
        if tier == "macro":
            sheet_w = max(0.08, xr_z - xl_z)
            w_cur = min(0.034, (sheet_w / n_bk) * 1.48 * params.card_width_scale)
            w_local[k] = (1.0 - t_bc) * width_m + t_bc * w_cur

        # Outward normal: spherical on crown dome, rearward (+Y) tilted slightly laterally on flared sheet
        nv_dom = np.array([math.sin(az_crown) * dome_blend, -math.cos(az_crown) * dome_blend, (1.0 - dome_blend) * 0.9])
        nv_bc = np.array([0.35 * u_frac, 1.0, 0.05])
        nv = (1.0 - t_bc) * nv_dom + t_bc * nv_bc
        nv /= max(np.linalg.norm(nv), 1e-8)
        nrm[k] = nv

    w_prof = w_local * (0.28 + 0.72 * np.sin(np.clip(s_arr / 0.30, 0.0, 1.0) * 0.5 * math.pi))
    s_tip_w = np.maximum(0.0, (s_arr - 0.68) / 0.32)
    tip_taper = np.where(s_arr < 0.68, 1.0, np.maximum(0.04, 1.0 - (s_tip_w ** 1.35)))
    w_prof = w_prof * tip_taper
    w_prof[-1] = width_m * 0.03

    t_prof = thick_m * (0.45 + 0.55 * np.sin(np.clip(s_arr / 0.28, 0.0, 1.0) * 0.5 * math.pi))
    s_tip_t = np.maximum(0.0, (s_arr - 0.60) / 0.40)
    t_prof = t_prof * np.where(s_arr < 0.60, 1.0, np.maximum(0.08, 1.0 - (s_tip_t ** 1.25)))

    return HairCardRecord(
        card_id=card_id,
        tier=tier,
        zone=zone,
        ctrl_xyz=xyz,
        ctrl_width_m=w_prof,
        ctrl_thick_m=t_prof,
        ctrl_normal=nrm,
    )


def synthesize_hair_card_set(obs: Dict[str, Any], params: HairStyleParams) -> Tuple[List[HairCardRecord], List[MeshPart]]:
    """Generate complete multi-scale HairCardSet (Macro + Medium + Fine + Tail Bundles) strictly from 2D obs."""
    hc = obs["head_center"]
    sk_r = obs["skull_radii"]
    carved = obs["carved"]
    bangs_obs = obs["bangs_obs"]
    bc = carved.get("back_curtain")

    cards: List[HairCardRecord] = []
    cid_counter = 1

    b_xs = bangs_obs["xs_world"]
    b_zt = bangs_obs["z_tip_world"]
    sweep = float(bangs_obs["sweep_bias"]) + params.bangs_sweep_bias

    def eval_bangs_tip_z(x_w: float) -> float:
        if len(b_xs) >= 4:
            return float(np.interp(x_w, b_xs, b_zt)) + params.bangs_tip_z_offset_mm * 0.001
        return float(hc[2] + 0.05 * sk_r[2]) + params.bangs_tip_z_offset_mm * 0.001

    # ------------------------------------------------------------------
    # TIER 1A: Front Bangs Macro Cards (clamped cleanly to forehead/face width!)
    # ------------------------------------------------------------------
    n_bf = max(12, int(params.n_macro_front))
    bangs_az_max = math.radians(46.0)
    base_az = np.linspace(-bangs_az_max, bangs_az_max, n_bf)
    r_front_est = float(np.mean([_interp_radial_surface(carved, a, hc[2] + 0.02) for a in base_az]))

    peak_azs = [math.asin(np.clip((px - hc[0]) / max(r_front_est, 0.05), -0.78, 0.78)) for px in bangs_obs["peak_xs_world"]]
    used_peaks = set()
    front_az_list: List[float] = []
    for a in base_az:
        best_p = None
        best_d = 0.13
        for pi, pa in enumerate(peak_azs):
            if pi in used_peaks:
                continue
            d = abs(pa - a)
            if d < best_d:
                best_d = d
                best_p = (pi, pa)
        if best_p is not None:
            used_peaks.add(best_p[0])
            front_az_list.append(0.55 * best_p[1] + 0.45 * a)
        else:
            front_az_list.append(float(a))
    front_az_list.sort()

    arc_step_f = (2.0 * bangs_az_max * r_front_est) / max(n_bf, 1)
    w_macro_f = min(0.028, arc_step_f * 1.38 * params.card_width_scale)
    t_macro = min(0.0065, params.ridge_thickness_mm * 0.00085)

    for i, az_tip in enumerate(front_az_list):
        r_loc = _interp_radial_surface(carved, az_tip, hc[2] + 0.02) * params.radial_scale_front
        x_tip = hc[0] + r_loc * math.sin(az_tip)
        z_tip = eval_bangs_tip_z(x_tip)
        az_root = float(np.clip(az_tip - sweep * 0.35, -bangs_az_max * 1.12, bangs_az_max * 1.12))
        rad_stagger = (0.0020 if (i % 2 == 0) else -0.0014)
        cards.append(
            _trace_whorl_to_tip_card(
                obs=obs,
                params=params,
                az_root=az_root,
                az_tip=az_tip,
                z_tip=z_tip,
                width_m=w_macro_f,
                thick_m=t_macro,
                radial_offset_m=rad_stagger,
                radial_zone_scale=params.radial_scale_front,
                curl_inward_m=max(0.0, params.side_curl_inward_mm * 0.0005),
                flare_out_m=0.0,
                zone="front_bangs",
                tier="macro",
                card_id=cid_counter,
                n_stations=11,
            )
        )
        cid_counter += 1

    # ------------------------------------------------------------------
    # TIER 1B: Side Framing Macro Locks (Left + Right: +/- [50 deg, 105 deg])
    # ------------------------------------------------------------------
    n_se = int(params.n_macro_side_each)
    side_az_deg = np.linspace(50.0, 105.0, n_se)
    r_side_est = float(np.mean([_interp_radial_surface(carved, math.radians(a), hc[2]) for a in side_az_deg]))
    arc_step_s = (math.radians(56.0) * r_side_est) / max(n_se, 1)
    w_macro_s = min(0.032, arc_step_s * 1.42 * params.card_width_scale)

    for sign_lr, zname in [(+1.0, "side_left"), (-1.0, "side_right")]:
        for i, adeg in enumerate(side_az_deg):
            az = sign_lr * math.radians(float(adeg))
            z_bot = _interp_az_1d(carved, carved["z_bot_az"], az) + params.side_drop_z_offset_mm * 0.001
            rad_stagger = 0.0022 if (i % 2 == 0) else -0.0014
            cards.append(
                _trace_whorl_to_tip_card(
                    obs=obs,
                    params=params,
                    az_root=az,
                    az_tip=az,
                    z_tip=z_bot,
                    width_m=w_macro_s,
                    thick_m=t_macro * 1.05,
                    radial_offset_m=rad_stagger,
                    radial_zone_scale=params.radial_scale_side,
                    curl_inward_m=params.side_curl_inward_mm * 0.001,
                    flare_out_m=0.0,
                    zone=zname,
                    tier="macro",
                    card_id=cid_counter,
                    n_stations=12,
                )
            )
            cid_counter += 1

    # ------------------------------------------------------------------
    # TIER 1C: Back Canopy Macro Locks (direct Back-Curtain surface tracing if long wide hair!)
    # ------------------------------------------------------------------
    n_bk = int(params.n_macro_back)
    if bc is not None:
        n_bk_use = max(n_bk, 18)
        u_vals = np.linspace(-0.96, 0.96, n_bk_use)
        for i, u_f in enumerate(u_vals):
            # Map u_f in [-1, 1] (left -X to right +X) onto rear crown azimuth [-110 deg .. -180/+180 .. +110 deg]
            az_deg = 180.0 - 68.0 * float(u_f)  # u=-1 (-X right side) -> 248 (-112 deg); u=+1 (+X left side) -> 112 deg
            az = math.radians(az_deg)
            if az > math.pi:
                az -= 2.0 * math.pi
            z_bot = float(np.interp(u_f, bc["u_grid"], bc["z_bot_u"])) + params.back_drop_z_offset_mm * 0.001
            rad_stagger = 0.0024 if (i % 2 == 0) else -0.0018
            cards.append(
                _trace_whorl_to_back_curtain_card(
                    obs=obs,
                    params=params,
                    u_frac=float(u_f),
                    az_crown=az,
                    z_tip=z_bot,
                    width_m=0.026 * params.card_width_scale,
                    thick_m=t_macro * 1.05,
                    radial_offset_m=rad_stagger,
                    zone="back",
                    tier="macro",
                    card_id=cid_counter,
                    n_stations=16,
                )
            )
            cid_counter += 1
    else:
        back_az_deg = np.linspace(110.0, 250.0, n_bk)
        r_back_est = float(np.mean([_interp_radial_surface(carved, math.radians(a), hc[2]) for a in back_az_deg]))
        arc_step_b = (math.radians(140.0) * r_back_est) / max(n_bk, 1)
        w_macro_b = min(0.034, arc_step_b * 1.44 * params.card_width_scale)

        for i, adeg in enumerate(back_az_deg):
            az = math.radians(float(adeg))
            if az > math.pi:
                az -= 2.0 * math.pi
            z_bot = _interp_az_1d(carved, carved["z_bot_az"], az) + params.back_drop_z_offset_mm * 0.001
            rad_stagger = 0.0022 if (i % 2 == 0) else -0.0018
            cards.append(
                _trace_whorl_to_tip_card(
                    obs=obs,
                    params=params,
                    az_root=az,
                    az_tip=az,
                    z_tip=z_bot,
                    width_m=w_macro_b,
                    thick_m=t_macro * 1.05,
                    radial_offset_m=rad_stagger,
                    radial_zone_scale=params.radial_scale_back,
                    curl_inward_m=0.0,
                    flare_out_m=params.back_flare_mm * 0.001,
                    zone="back",
                    tier="macro",
                    card_id=cid_counter,
                    n_stations=14,
                )
            )
            cid_counter += 1

    # ------------------------------------------------------------------
    # TIER 2: Medium Layered Relief Cards (calibrated 12-36 cm^2 open arched-V blades!)
    # ------------------------------------------------------------------
    n_med = int(params.n_medium_cards)
    spread_m = params.layer_radial_spread_mm * 0.001
    n_med_f = max(4, int(round(0.42 * n_med)))
    n_med_s = max(4, int(round(0.26 * n_med)))
    if n_med_s % 2 == 1:
        n_med_s += 1
    n_med_b = max(4, n_med - n_med_f - n_med_s)

    for i, az_tip in enumerate(np.linspace(-bangs_az_max * 0.90, bangs_az_max * 0.90, n_med_f)):
        r_loc = _interp_radial_surface(carved, float(az_tip), hc[2] + 0.02) * params.radial_scale_front
        x_tip = hc[0] + r_loc * math.sin(float(az_tip))
        z_tip = eval_bangs_tip_z(x_tip) + (0.005 if (i % 2 == 0) else -0.002)
        az_root = float(np.clip(az_tip - sweep * 0.38, -bangs_az_max, bangs_az_max))
        r_off = spread_m * (0.85 if i % 2 == 0 else -0.45)
        rec = _trace_whorl_to_tip_card(
            obs=obs,
            params=params,
            az_root=az_root,
            az_tip=float(az_tip),
            z_tip=z_tip,
            width_m=0.014 * params.card_width_scale,
            thick_m=t_macro * 0.65,
            radial_offset_m=r_off,
            radial_zone_scale=params.radial_scale_front,
            curl_inward_m=max(0.0, params.side_curl_inward_mm * 0.0005),
            flare_out_m=0.0,
            zone="front_bangs",
            tier="medium",
            card_id=cid_counter,
            n_stations=9,
        )
        rec.ctrl_xyz = rec.ctrl_xyz[1:]
        rec.ctrl_width_m = rec.ctrl_width_m[1:]
        rec.ctrl_thick_m = rec.ctrl_thick_m[1:]
        rec.ctrl_normal = rec.ctrl_normal[1:]
        cards.append(rec)
        cid_counter += 1

    for sign_lr, zname in [(+1.0, "side_left"), (-1.0, "side_right")]:
        for i, adeg in enumerate(np.linspace(54.0, 100.0, n_med_s // 2)):
            az = sign_lr * math.radians(float(adeg))
            z_bot = _interp_az_1d(carved, carved["z_bot_az"], az) + params.side_drop_z_offset_mm * 0.001 + 0.012
            r_off = spread_m * (0.80 if i % 2 == 0 else -0.45)
            rec = _trace_whorl_to_tip_card(
                obs=obs,
                params=params,
                az_root=az,
                az_tip=az,
                z_tip=z_bot,
                width_m=0.013 * params.card_width_scale,
                thick_m=t_macro * 0.65,
                radial_offset_m=r_off,
                radial_zone_scale=params.radial_scale_side,
                curl_inward_m=params.side_curl_inward_mm * 0.0011,
                flare_out_m=0.0,
                zone=zname,
                tier="medium",
                card_id=cid_counter,
                n_stations=9,
            )
            rec.ctrl_xyz = rec.ctrl_xyz[1:]
            rec.ctrl_width_m = rec.ctrl_width_m[1:]
            rec.ctrl_thick_m = rec.ctrl_thick_m[1:]
            rec.ctrl_normal = rec.ctrl_normal[1:]
            cards.append(rec)
            cid_counter += 1

    if bc is not None:
        for i, u_f in enumerate(np.linspace(-0.88, 0.88, n_med_b)):
            az_deg = 180.0 - 62.0 * float(u_f)
            az = math.radians(az_deg)
            if az > math.pi:
                az -= 2.0 * math.pi
            z_bot = float(np.interp(u_f, bc["u_grid"], bc["z_bot_u"])) + params.back_drop_z_offset_mm * 0.001 + 0.025
            r_off = spread_m * (0.85 if i % 2 == 0 else -0.40)
            rec = _trace_whorl_to_back_curtain_card(
                obs=obs,
                params=params,
                u_frac=float(u_f),
                az_crown=az,
                z_tip=z_bot,
                width_m=0.014 * params.card_width_scale,
                thick_m=t_macro * 0.65,
                radial_offset_m=r_off,
                zone="back",
                tier="medium",
                card_id=cid_counter,
                n_stations=12,
            )
            rec.ctrl_xyz = rec.ctrl_xyz[2:]
            rec.ctrl_width_m = rec.ctrl_width_m[2:]
            rec.ctrl_thick_m = rec.ctrl_thick_m[2:]
            rec.ctrl_normal = rec.ctrl_normal[2:]
            cards.append(rec)
            cid_counter += 1
    else:
        for i, adeg in enumerate(np.linspace(118.0, 242.0, n_med_b)):
            az = math.radians(float(adeg))
            if az > math.pi:
                az -= 2.0 * math.pi
            z_bot = _interp_az_1d(carved, carved["z_bot_az"], az) + params.back_drop_z_offset_mm * 0.001 + 0.020
            r_off = spread_m * (0.85 if i % 2 == 0 else -0.40)
            rec = _trace_whorl_to_tip_card(
                obs=obs,
                params=params,
                az_root=az,
                az_tip=az,
                z_tip=z_bot,
                width_m=0.013 * params.card_width_scale,
                thick_m=t_macro * 0.65,
                radial_offset_m=r_off,
                radial_zone_scale=params.radial_scale_back,
                curl_inward_m=0.0,
                flare_out_m=params.back_flare_mm * 0.001,
                zone="back",
                tier="medium",
                card_id=cid_counter,
                n_stations=10,
            )
            rec.ctrl_xyz = rec.ctrl_xyz[2:]
            rec.ctrl_width_m = rec.ctrl_width_m[2:]
            rec.ctrl_thick_m = rec.ctrl_thick_m[2:]
            rec.ctrl_normal = rec.ctrl_normal[2:]
            cards.append(rec)
            cid_counter += 1

    # ------------------------------------------------------------------
    # TIER 3: Fine Accent & Wisp Cards (< 10 cm^2 open arched-V strands!)
    # ------------------------------------------------------------------
    n_fine = int(params.n_fine_cards)
    n_fine_f = max(5, int(round(0.60 * n_fine)))
    n_fine_s = max(4, n_fine - n_fine_f)
    for i, az_tip in enumerate(np.linspace(-bangs_az_max * 0.85, bangs_az_max * 0.85, n_fine_f)):
        r_loc = _interp_radial_surface(carved, float(az_tip), hc[2] + 0.02) * params.radial_scale_front
        x_tip = hc[0] + r_loc * math.sin(float(az_tip))
        z_tip = eval_bangs_tip_z(x_tip) - 0.002
        rec = _trace_whorl_to_tip_card(
            obs=obs,
            params=params,
            az_root=float(az_tip - sweep * 0.20),
            az_tip=float(az_tip),
            z_tip=z_tip,
            width_m=0.0055 * params.card_width_scale,
            thick_m=0.0016,
            radial_offset_m=spread_m * 0.95,
            radial_zone_scale=params.radial_scale_front,
            curl_inward_m=0.0015,
            flare_out_m=0.0,
            zone="front_bangs",
            tier="fine",
            card_id=cid_counter,
            n_stations=9,
        )
        rec.ctrl_xyz = rec.ctrl_xyz[4:]
        rec.ctrl_width_m = rec.ctrl_width_m[4:]
        rec.ctrl_thick_m = rec.ctrl_thick_m[4:]
        rec.ctrl_normal = rec.ctrl_normal[4:]
        cards.append(rec)
        cid_counter += 1

    for i in range(n_fine_s):
        sign_lr = 1.0 if (i % 2 == 0) else -1.0
        az = sign_lr * math.radians(54.0 + 18.0 * (i // 2) / max(n_fine_s // 2, 1))
        z_bot = max(hc[2] - 0.16, _interp_az_1d(carved, carved["z_bot_az"], az) + params.side_drop_z_offset_mm * 0.001 - 0.004)
        rec = _trace_whorl_to_tip_card(
            obs=obs,
            params=params,
            az_root=az,
            az_tip=az,
            z_tip=z_bot,
            width_m=0.0052 * params.card_width_scale,
            thick_m=0.0015,
            radial_offset_m=spread_m * 0.90,
            radial_zone_scale=params.radial_scale_side,
            curl_inward_m=params.side_curl_inward_mm * 0.0012,
            flare_out_m=0.0,
            zone="side_left" if sign_lr > 0 else "side_right",
            tier="fine",
            card_id=cid_counter,
            n_stations=9,
        )
        rec.ctrl_xyz = rec.ctrl_xyz[4:]
        rec.ctrl_width_m = rec.ctrl_width_m[4:]
        rec.ctrl_thick_m = rec.ctrl_thick_m[4:]
        rec.ctrl_normal = rec.ctrl_normal[4:]
        cards.append(rec)
        cid_counter += 1

    # ------------------------------------------------------------------
    # TIER 4: Tail / Protruding Appendage Card Bundles (radius-adaptive slim locks!)
    # ------------------------------------------------------------------
    for ti, app in enumerate(carved["appendages"]):
        knots = app["knots_xyz"]
        radii = np.minimum(app["radii_m"] * params.tail_radius_scale, 0.022)
        K_t = len(knots)
        if K_t < 4:
            continue
        tang = np.zeros_like(knots)
        tang[0] = knots[1] - knots[0]
        tang[-1] = knots[-1] - knots[-2]
        tang[1:-1] = knots[2:] - knots[:-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)

        ref = np.array([1.0, 0.0, 0.0]) if abs(tang[0, 0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u0 = np.cross(tang[0], ref)
        u0 /= max(np.linalg.norm(u0), 1e-9)
        u_arr = np.zeros_like(knots)
        v_arr = np.zeros_like(knots)
        u_arr[0] = u0
        v_arr[0] = np.cross(tang[0], u0)
        for k in range(1, K_t):
            uk = u_arr[k - 1] - np.dot(u_arr[k - 1], tang[k]) * tang[k]
            if np.linalg.norm(uk) < 1e-6:
                uk = np.cross(tang[k], np.array([0.0, 0.0, 1.0]))
            uk /= max(np.linalg.norm(uk), 1e-9)
            u_arr[k] = uk
            v_arr[k] = np.cross(tang[k], uk)

        med_r = float(app.get("median_radius_m", np.median(radii)))
        if med_r < 0.011:
            n_tc = 3
            max_cw = 0.012
            max_ct = 0.0032
        elif med_r < 0.016:
            n_tc = 5
            max_cw = 0.018
            max_ct = 0.0045
        else:
            n_tc = min(int(params.tail_cards_per_bundle), 8)
            max_cw = 0.022
            max_ct = 0.0052
        if app["span_m"] < 0.14:
            n_tc = max(3, n_tc // 2)

        s_t = np.linspace(0.0, 1.0, K_t)
        s_tw = np.maximum(0.0, (s_t - 0.65) / 0.35)
        s_tt = np.maximum(0.0, (s_t - 0.60) / 0.40)
        for ci in range(n_tc):
            phi = 2.0 * math.pi * ci / n_tc
            twist = 0.22 * s_t
            c_dir = (
                np.cos(phi + twist)[:, None] * u_arr
                + np.sin(phi + twist)[:, None] * v_arr
            )
            r_card = radii * (0.55 + 0.16 * (ci % 2))
            c_xyz = knots + c_dir * r_card[:, None]
            c_w = np.minimum(max_cw, (2.0 * math.pi * np.maximum(radii, 0.006) / max(n_tc, 1)) * 1.40 * params.card_width_scale)
            c_w = c_w * np.where(s_t < 0.65, 1.0, np.maximum(0.06, 1.0 - (s_tw ** 1.3)))
            c_t = np.minimum(max_ct, np.maximum(0.0018, radii * 0.24)) * np.where(s_t < 0.60, 1.0, np.maximum(0.10, 1.0 - s_tt))
            cards.append(
                HairCardRecord(
                    card_id=cid_counter,
                    tier="tail",
                    zone=f"tail_{ti}",
                    ctrl_xyz=c_xyz,
                    ctrl_width_m=c_w,
                    ctrl_thick_m=c_t,
                    ctrl_normal=c_dir,
                )
            )
            cid_counter += 1


    # Convert every HairCardRecord into a clean manifold MeshPart
    # Macro & Tail use slim closed diamond blades (solid from every angle); Medium & Fine use crisp open arched-V ribbons!
    parts: List[MeshPart] = []
    zone_colors = {
        "front_bangs": (235, 120, 95),
        "side_left": (115, 185, 230),
        "side_right": (115, 185, 230),
        "back": (145, 125, 215),
    }
    for rec in cards:
        use_closed = rec.tier in ("macro", "tail")
        V_c, F_c = build_blade_ribbon_mesh(
            rec.ctrl_xyz,
            rec.ctrl_width_m,
            rec.ctrl_thick_m,
            rec.ctrl_normal,
            closed_diamond=use_closed,
        )
        col = zone_colors.get(rec.zone, (130, 200, 145))
        parts.append(
            MeshPart(
                name=f"L4_hair_{rec.tier}_{rec.zone}_{rec.card_id:03d}",
                layer="L4_hair",
                part_id=PART_HAIR,
                vertices=V_c,
                faces=F_c,
                normals=compute_vertex_normals(V_c, F_c),
                region_ids=np.full(len(F_c), rec.card_id, dtype=np.int32),
                color_rgb=col,
                metadata={"tier": rec.tier, "zone": rec.zone, "card_id": rec.card_id},
            )
        )
    return cards, parts


def combine_hair_parts(parts: List[MeshPart]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate list of HairCard MeshParts into unified (V, F, card_id_per_face)."""
    vs, fs, cids = [], [], []
    off = 0
    for p in parts:
        vs.append(p.vertices)
        fs.append(p.faces + off)
        cids.append(p.region_ids if p.region_ids is not None else np.ones(len(p.faces), dtype=np.int32))
        off += len(p.vertices)
    return np.vstack(vs), np.vstack(fs), np.concatenate(cids)
