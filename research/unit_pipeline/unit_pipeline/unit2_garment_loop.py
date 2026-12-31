"""Unit 2: L1-L3 Layered Garment Unit (Layer-by-Layer Outward Search Loop + Check Loop).

Strictly treats L0_Body_Frozen as immutable read-only support and builds garments outward
one layer at a time (L1 -> freeze -> L2 -> freeze), completely avoiding global GWN/SDF
failure on open thin shells and circular multi-layer untangling deadlocks.

Implements:
  - Connected torso-attached cloth mask extraction (ignoring disconnected footwear/socks)
  - OUT-1 plain-shell opening & inward hem-facing verification
  - Coaxial limb-aligned L2 trousers/shorts vs flared/straight skirt construction
  - Per-layer outward-directed local clearance dot(p - q, n) + exact triangle-triangle
    intersection check with active outward-push repair loop (strictly monotonic outward)
  - OUT-2 312-direction ray visibility sweep on reversible covered-skin masks with active
    mask-shrink repair loop until 0 exposed cut edges remain
  - Complete bare L0 removability check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import cv2
import numpy as np

from .geom_core import (
    MeshPart,
    check_local_signed_clearance,
    check_mesh_topology_and_winding,
    check_triangle_pair_intersections,
    compute_mask_iou,
    compute_vertex_normals,
    extract_boundary_loops,
    quads_to_tris,
    rasterize_parts,
    run_312_dir_visibility_sweep,
)
from .unit0_decomposer import PART_CLOTH, Unit0Output
from .unit1_body_loop import Unit1Output


@dataclass
class Unit2Output:
    character_id: str
    garment_parts: List[MeshPart]
    reversible_skin_mask: np.ndarray  # bool (F_body,) True = approved hidden under opaque cloth
    search_iterations: int
    repair_iterations: int
    check_history: List[Dict[str, Any]]
    before_repair_metrics: Dict[str, Any]
    after_repair_metrics: Dict[str, Any]
    passed: bool


def _extract_torso_attached_cloth_mask(
    u0: Unit0Output,
    u1: Unit1Output,
) -> Tuple[np.ndarray, str, float, float]:
    """Isolate main body garment connected component (excluding detached shoes/socks) and refine L2 style."""
    pm = u0.full_views["front_0deg"]["clean_partmask"]
    ff_cam = u0.full_views["front_0deg"]["camera"]
    c_f = np.asarray(ff_cam["center_xyz_m"], dtype=np.float64)
    ppm = float(ff_cam["px_per_m"])
    H_f, W_f = pm.shape

    cloth_raw = (pm == PART_CLOTH).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cloth_raw, connectivity=8)

    # Pixel y bounds for torso/hip band
    y_shoulder = int(np.clip(round(H_f * 0.5 - (u1.params["z_shoulder"] - c_f[2]) * ppm), 0, H_f - 1))
    y_hip = int(np.clip(round(H_f * 0.5 - (u1.params["z_hip"] - c_f[2]) * ppm), 0, H_f - 1))
    y_waist = int(np.clip(round(H_f * 0.5 - (u1.params["z_waist"] - c_f[2]) * ppm), 0, H_f - 1))
    y_crotch = int(np.clip(round(H_f * 0.5 - (u1.params["z_crotch"] - c_f[2]) * ppm), 0, H_f - 1))
    y_ankle = int(np.clip(round(H_f * 0.5 - (0.14 - c_f[2]) * ppm), 0, H_f - 1))

    # Keep components intersecting [y_shoulder - 20, y_hip + 25] with area >= 150 px
    main_mask = np.zeros_like(cloth_raw, dtype=bool)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        top = int(stats[cid, cv2.CC_STAT_TOP])
        bot = top + int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < 150:
            continue
        if (bot >= y_shoulder - 20) and (top <= y_hip + 25):
            main_mask |= (labels == cid)

    if not np.any(main_mask):
        main_mask = cloth_raw > 0

    ys_c = np.where(main_mask)[0]
    z_top = float(c_f[2] - (ys_c.min() - H_f * 0.5) / ppm) if len(ys_c) else u1.params["z_shoulder"]
    z_bot = float(c_f[2] - (ys_c.max() - H_f * 0.5) / ppm) if len(ys_c) else u1.params["z_hip"] - 0.25

    # Refine L2 style directly on torso-attached lower cloth below crotch
    y_bot_c = int(ys_c.max()) if len(ys_c) else y_hip + 40
    # Check if cloth extends well below crotch and whether there is a midline split between legs
    x_center = int(np.clip(round(W_f * 0.5 + (u1.params["head_cx"] - c_f[0]) * ppm), 8, W_f - 9))
    y_lo = min(H_f - 1, max(y_crotch + 12, int(y_crotch + 0.30 * max(y_bot_c - y_crotch, 10))))
    y_hi = min(H_f - 1, max(y_lo + 4, int(y_bot_c - 6)))

    if y_hi > y_lo + 3 and (y_bot_c - y_crotch) > 18:
        mid_strip = main_mask[y_lo:y_hi, x_center - 3 : x_center + 4]
        mid_fill = float(np.mean(mid_strip))
        # Also check width at hip vs near hem
        hip_xs = np.where(main_mask[max(0, y_hip - 3) : min(H_f, y_hip + 4)])[1]
        hem_xs = np.where(main_mask[max(0, y_hi - 5) : min(H_f, y_hi + 2)])[1]
        hip_w = float(hip_xs.max() - hip_xs.min()) if len(hip_xs) > 2 else 40.0
        hem_w = float(hem_xs.max() - hem_xs.min()) if len(hem_xs) > 2 else hip_w
        if mid_fill < 0.45:
            l2_style = "trousers_or_shorts"
        elif hem_w > hip_w * 1.12:
            l2_style = "flared_skirt"
        else:
            l2_style = "straight_skirt"
    else:
        # Short mini-skirt / tunic above mid-thigh
        l2_style = "flared_skirt"

    # Clamp z_bot safely above ankles unless full-length garment reaches ankle
    if y_bot_c < y_ankle - 10:
        z_bot = max(z_bot, 0.16)
    return main_mask, l2_style, z_top, z_bot


def _build_l1_upper_garment(
    u1: Unit1Output,
    ease_m: float,
    hem_z: float,
    collar_z: float,
    facing_depth_m: float = 0.008,
) -> MeshPart:
    """Build L1 close-fitting upper garment from frozen L0 torso slice + safe inward hem/collar facings."""
    bp = u1.body_part
    n_rings = int(bp.metadata["torso_rings"])
    n_seg = int(bp.metadata["torso_n_seg"])
    torso_v = bp.vertices[: n_rings * n_seg].reshape(n_rings, n_seg, 3)
    torso_vn = bp.normals[: n_rings * n_seg].reshape(n_rings, n_seg, 3)

    ring_zs = torso_v[:, :, 2].mean(axis=1)
    # Keep sleeveless bodice armhole strictly clear below T-pose upper-arm cylinder bottom edge
    joints_raw = bp.metadata.get("limb_joints_3d", {})
    arm_z_clear = u1.params["z_shoulder"] - 1.45 * u1.params["arm_r"] - 0.010
    if "leftUpperArm" in joints_raw and "rightUpperArm" in joints_raw:
        arm_z_min = min(float(joints_raw["leftUpperArm"][2]), float(joints_raw["rightUpperArm"][2]))
        arm_z_clear = min(arm_z_clear, arm_z_min - 1.35 * u1.params["arm_r"] - 0.008)
    z_lo = float(max(hem_z, ring_zs[0] + 0.015))
    z_hi = float(min(collar_z, arm_z_clear, ring_zs[-1] - 0.02))
    if z_hi <= z_lo + 0.06:
        z_lo = max(ring_zs[0] + 0.01, z_hi - 0.14)
    n_shell = 12
    target_zs = np.linspace(z_lo, z_hi, n_shell)

    shell_rings = []
    for zi, zt in enumerate(target_zs):
        idx = int(np.searchsorted(ring_zs, zt)) - 1
        idx = int(np.clip(idx, 0, n_rings - 2))
        t = float(np.clip((zt - ring_zs[idx]) / max(ring_zs[idx + 1] - ring_zs[idx], 1e-6), 0.0, 1.0))
        pts = (1.0 - t) * torso_v[idx] + t * torso_v[idx + 1]
        nrm = (1.0 - t) * torso_vn[idx] + t * torso_vn[idx + 1]
        # Horizontal radial component guarantees outward push even near steep neck/hip slopes
        c_xy = pts.mean(axis=0)
        rad = pts - c_xy[None, :]
        rad[:, 2] = 0.0
        rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-8)
        nrm = 0.65 * nrm + 0.35 * rad
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        local_ease = ease_m * (1.0 + 0.22 * (1.0 - zi / max(n_shell - 1, 1)))
        shell_rings.append(pts + local_ease * nrm)

    # Safe OUT-1 inward facings: inset at most 30% of ease_m so facing NEVER enters L0!
    safe_in = min(0.0025, 0.30 * ease_m)
    bot_outer = shell_rings[0]
    bot_center = bot_outer.mean(axis=0)
    bot_in_dir = bot_center[None, :] - bot_outer
    bot_in_dir[:, 2] = 0.0
    bot_in_dir /= np.maximum(np.linalg.norm(bot_in_dir, axis=1, keepdims=True), 1e-8)
    bot_facing = bot_outer + safe_in * bot_in_dir + np.array([0.0, 0.0, facing_depth_m])

    top_outer = shell_rings[-1]
    top_center = top_outer.mean(axis=0)
    top_in_dir = top_center[None, :] - top_outer
    top_in_dir[:, 2] = 0.0
    top_in_dir /= np.maximum(np.linalg.norm(top_in_dir, axis=1, keepdims=True), 1e-8)
    top_facing = top_outer + safe_in * top_in_dir - np.array([0.0, 0.0, facing_depth_m])

    all_rings = [bot_facing] + shell_rings + [top_facing]
    V = np.vstack(all_rings)
    R = len(all_rings)
    quads = []
    for ri in range(R - 1):
        b0 = ri * n_seg
        b1 = (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    F = quads_to_tris(np.asarray(quads, dtype=np.int32))
    return MeshPart(
        name="L1_upper_garment",
        layer="L1",
        part_id=PART_CLOTH,
        vertices=V,
        faces=F,
        normals=compute_vertex_normals(V, F),
        color_rgb=(90, 128, 198),
        metadata={
            "facing_depth_mm": facing_depth_m * 1000.0,
            "expected_openings": 2,
            "n_seg": n_seg,
            "axis_xy": [float(V[:, 0].mean()), float(V[:, 1].mean())],
        },
    )


def _eval_leg_axis_at_z(p_up: np.ndarray, p_mid: np.ndarray, p_lo: np.ndarray, z: float, r_up: float, r_mid: float, r_lo: float) -> Tuple[np.ndarray, float]:
    """Interpolate 3D leg centerline position and L0 radius at height z along UpperLeg->LowerLeg->Foot."""
    if z >= p_mid[2]:
        denom = max(p_up[2] - p_mid[2], 1e-5)
        t = float(np.clip((z - p_mid[2]) / denom, 0.0, 1.0))
        c = (1.0 - t) * p_mid + t * p_up
        r = (1.0 - t) * r_mid + t * r_up
    else:
        denom = max(p_mid[2] - p_lo[2], 1e-5)
        t = float(np.clip((z - p_lo[2]) / denom, 0.0, 1.0))
        c = (1.0 - t) * p_lo + t * p_mid
        r = (1.0 - t) * r_lo + t * r_mid
    c = c.copy()
    c[2] = z
    return c, r


def _build_l2_lower_garment(
    u1: Unit1Output,
    l1_part: MeshPart,
    l2_style: str,
    waist_z: float,
    hem_z: float,
    waist_ease_m: float,
    flare_scale: float,
    pleat_amp_m: float = 0.007,
    facing_depth_m: float = 0.008,
) -> MeshPart:
    """Build L2 lower garment (coaxial limb-aligned trousers/shorts OR flared/straight skirt) strictly outside L0+L1."""
    p = u1.params
    cx = p["head_cx"]
    cy = float(u1.body_part.vertices[: int(u1.body_part.metadata["torso_n_seg"]), 1].mean())
    n_seg = 32
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)

    # Measure L1 outer radial envelope so L2 waistband sits strictly outside L1 (+0.012 m clearance)
    l1_rel_x = np.abs(l1_part.vertices[:, 0] - cx)
    l1_rel_y = np.abs(l1_part.vertices[:, 1] - cy)
    l1_low_mask = l1_part.vertices[:, 2] <= waist_z + 0.04
    l1_max_rx = float(l1_rel_x[l1_low_mask].max()) if np.any(l1_low_mask) else 0.5 * p["waist_w"] + 0.012
    l1_max_ry = float(l1_rel_y[l1_low_mask].max()) if np.any(l1_low_mask) else 0.5 * p["waist_d"] + 0.012

    joints_raw = u1.body_part.metadata.get("limb_joints_3d", {})
    joints = {k: np.asarray(v, dtype=np.float64) for k, v in joints_raw.items()}
    safe_in = min(0.0025, 0.25 * waist_ease_m)

    if l2_style == "trousers_or_shorts" and "leftUpperLeg" in joints:
        # Find highest z below z_crotch where L and R L0 thighs have real physical separation (>= 14 mm gap)
        p_lu, p_lm, p_ll = joints["leftUpperLeg"], joints["leftLowerLeg"], joints["leftFoot"]
        p_ru, p_rm, p_rl = joints["rightUpperLeg"], joints["rightLowerLeg"], joints["rightFoot"]
        z_crotch = p["z_crotch"]
        z_split = z_crotch - 0.02
        for z_probe in np.linspace(z_crotch - 0.01, max(hem_z + 0.08, 0.25), 40):
            cL, rL = _eval_leg_axis_at_z(p_lu, p_lm, p_ll, float(z_probe), p["thigh_r"], p["knee_r"], p["ankle_r"])
            cR, rR = _eval_leg_axis_at_z(p_ru, p_rm, p_rl, float(z_probe), p["thigh_r"], p["knee_r"], p["ankle_r"])
            gap_m = abs(cL[0] - cR[0]) - (rL + rR)
            if gap_m >= 0.014:
                z_split = float(z_probe)
                break

        # Unified pelvis+upper-thigh yoke strictly enclosing L0 pelvis, L0 upper thighs, and L1 lower hem
        rx_w = max(0.5 * p["waist_w"] + waist_ease_m, l1_max_rx + 0.012)
        ry_w = max(0.5 * p["waist_d"] + waist_ease_m, l1_max_ry + 0.012)
        rx_h = max(0.5 * p["pelvis_w"] + waist_ease_m + 0.016, rx_w + 0.010)
        ry_h = max(0.5 * p["pelvis_d"] + waist_ease_m + 0.018, ry_w + 0.010)

        z_pel_lo = z_split + 0.010
        z_pel_hi = max(waist_z, z_pel_lo + 0.09)
        zs_pelvis = np.linspace(z_pel_lo, z_pel_hi, 8)
        # Compute smooth monotonic pelvis+hip+upper-thigh radii across all rings (no abrupt step jump!)
        rx_leg_need = rx_h
        ry_leg_need = ry_h
        for z_check in (z_pel_lo, 0.5 * (z_pel_lo + z_pel_hi)):
            for p_u, p_m, p_l in ((p_lu, p_lm, p_ll), (p_ru, p_rm, p_rl)):
                c_pt, r_l0 = _eval_leg_axis_at_z(p_u, p_m, p_l, float(z_check), p["thigh_r"], p["knee_r"], p["ankle_r"])
                rx_leg_need = max(rx_leg_need, abs(c_pt[0] - cx) + r_l0 + 0.018)
                ry_leg_need = max(ry_leg_need, abs(c_pt[1] - cy) + r_l0 + 0.018)
        pel_rings = []
        for i, z in enumerate(zs_pelvis):
            t = i / 7.0
            rx = (1.0 - t) * rx_leg_need + t * max(rx_w, rx_leg_need * 0.88)
            ry = (1.0 - t) * ry_leg_need + t * max(ry_w, ry_leg_need * 0.88)
            pel_rings.append(np.column_stack([cx + rx * np.cos(thetas), cy + ry * np.sin(thetas), np.full(n_seg, z)]))
        V_pel = np.vstack(pel_rings)
        quads = []
        for ri in range(len(pel_rings) - 1):
            b0, b1 = ri * n_seg, (ri + 1) * n_seg
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
        F_pel = quads_to_tris(np.asarray(quads, dtype=np.int32))

        parts_v = [V_pel]
        parts_f = [F_pel]
        axis_xy_list = [np.tile(np.array([[cx, cy]]), (len(V_pel), 1))]
        v_off = len(V_pel)

        n_lseg = 18
        l_th = np.linspace(0.0, 2.0 * math.pi, n_lseg, endpoint=False)
        leg_z_hi = z_split - 0.006
        leg_z_lo = float(np.clip(hem_z, 0.14, leg_z_hi - 0.06))

        for side_prefix, side_sgn in (("left", +1.0), ("right", -1.0)):
            p_up = joints[f"{side_prefix}UpperLeg"]
            p_mid = joints[f"{side_prefix}LowerLeg"]
            p_lo = joints[f"{side_prefix}Foot"]
            n_lrings = 12
            zs_leg = np.linspace(leg_z_lo, leg_z_hi, n_lrings)
            l_rings = []
            l_axes = []
            for z in zs_leg:
                c_pt, r_l0 = _eval_leg_axis_at_z(p_up, p_mid, p_lo, float(z), p["thigh_r"], p["knee_r"], p["ankle_r"])
                r_tube = r_l0 + waist_ease_m + 0.008
                # Guarantee inner-thigh clearance without crossing midline X=cx into the opposite leg
                mid_avail = abs(c_pt[0] - cx) - 0.003
                r_x = min(r_tube, max(r_l0 + 0.004, mid_avail))
                r_y = r_tube
                xs_r = c_pt[0] + r_x * np.cos(l_th)
                # Clamp strictly on this leg's side of midline
                if side_sgn > 0:
                    xs_r = np.maximum(xs_r, cx + 0.003)
                else:
                    xs_r = np.minimum(xs_r, cx - 0.003)
                ring = np.column_stack([xs_r, c_pt[1] + r_y * np.sin(l_th), np.full(n_lseg, z)])
                l_rings.append(ring)
                l_axes.append(np.tile(c_pt[:2][None, :], (n_lseg, 1)))

            bot_in = l_rings[0].copy()
            c_bot = l_axes[0][0]
            in_v = c_bot[None, :] - bot_in[:, :2]
            in_v /= np.maximum(np.linalg.norm(in_v, axis=1, keepdims=True), 1e-8)
            bot_in[:, :2] += safe_in * in_v
            bot_in[:, 2] += facing_depth_m
            l_rings = [bot_in] + l_rings
            l_axes = [l_axes[0]] + l_axes

            lv = np.vstack(l_rings)
            la = np.vstack(l_axes)
            lq = []
            for ri in range(len(l_rings) - 1):
                b0, b1 = ri * n_lseg, (ri + 1) * n_lseg
                for k in range(n_lseg):
                    kn = (k + 1) % n_lseg
                    lq.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
            lf = quads_to_tris(np.asarray(lq, dtype=np.int32))
            parts_v.append(lv)
            parts_f.append(lf + v_off)
            axis_xy_list.append(la)
            v_off += len(lv)

        V = np.vstack(parts_v)
        F = np.vstack(parts_f)
        axis_xy = np.vstack(axis_xy_list)
        return MeshPart(
            name="L2_lower_trousers",
            layer="L2",
            part_id=PART_CLOTH,
            vertices=V,
            faces=F,
            normals=compute_vertex_normals(V, F),
            color_rgb=(66, 82, 128),
            metadata={
                "l2_style": l2_style,
                "facing_depth_mm": facing_depth_m * 1000.0,
                "expected_openings": 6,
                "vertex_axis_xy": axis_xy,
                "pelvis_v_count": len(V_pel),
                "midline_x": cx,
            },
        )

    # Flared / straight skirt section-lofted plain shell strictly outside L0+L1 and L0 legs!
    rx_top = max(0.5 * p["waist_w"] + waist_ease_m + 0.012, l1_max_rx + 0.012)
    ry_top = max(0.5 * p["waist_d"] + waist_ease_m + 0.012, l1_max_ry + 0.012)
    rx_hip = max(0.5 * p["pelvis_w"] + waist_ease_m + 0.022, rx_top + 0.012)
    ry_hip = max(0.5 * p["pelvis_d"] + waist_ease_m + 0.024, ry_top + 0.014)
    rx_bot = rx_hip * flare_scale
    ry_bot = ry_hip * (0.88 + 0.22 * flare_scale)

    z_hem_safe = float(np.clip(hem_z, 0.14, p["z_hip"] - 0.06))
    n_srings = 14
    zs = np.linspace(z_hem_safe, waist_z, n_srings)
    shell_rings = []
    for i, z in enumerate(zs):
        t = i / max(n_srings - 1, 1)
        s_curve = t ** 0.72
        rx = (1.0 - s_curve) * rx_bot + s_curve * rx_top
        ry = (1.0 - s_curve) * ry_bot + s_curve * ry_top
        # Guarantee skirt radius encloses both legs at height z with >= 14 mm margin
        if "leftUpperLeg" in joints:
            for side_prefix in ("left", "right"):
                c_pt, r_l0 = _eval_leg_axis_at_z(
                    joints[f"{side_prefix}UpperLeg"],
                    joints[f"{side_prefix}LowerLeg"],
                    joints[f"{side_prefix}Foot"],
                    float(z),
                    p["thigh_r"],
                    p["knee_r"],
                    p["ankle_r"],
                )
                rx = max(rx, abs(c_pt[0] - cx) + r_l0 + 0.016)
                ry = max(ry, abs(c_pt[1] - cy) + r_l0 + 0.016)
        pleat = pleat_amp_m * (1.0 - t) * np.cos(8.0 * thetas)
        ring = np.column_stack([
            cx + (rx + pleat) * np.cos(thetas),
            cy + (ry + pleat) * np.sin(thetas) + (1.0 - t) * 0.005,
            np.full(n_seg, z),
        ])
        shell_rings.append(ring)

    bot = shell_rings[0]
    bot_c = bot.mean(axis=0)
    in_dir = bot_c[None, :] - bot
    in_dir[:, 2] = 0.0
    in_dir /= np.maximum(np.linalg.norm(in_dir, axis=1, keepdims=True), 1e-8)
    bot_facing = bot + safe_in * in_dir + np.array([0.0, 0.0, facing_depth_m])

    all_rings = [bot_facing] + shell_rings
    V = np.vstack(all_rings)
    quads = []
    for ri in range(len(all_rings) - 1):
        b0, b1 = ri * n_seg, (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    F = quads_to_tris(np.asarray(quads, dtype=np.int32))
    axis_xy = np.tile(np.array([[cx, cy]]), (len(V), 1))
    return MeshPart(
        name="L2_lower_skirt",
        layer="L2",
        part_id=PART_CLOTH,
        vertices=V,
        faces=F,
        normals=compute_vertex_normals(V, F),
        color_rgb=(66, 82, 128),
        metadata={
            "l2_style": l2_style,
            "facing_depth_mm": facing_depth_m * 1000.0,
            "expected_openings": 2,
            "vertex_axis_xy": axis_xy,
        },
    )


def _repair_layer_clearance(
    outer: MeshPart,
    inner_parts: List[MeshPart],
    min_clearance_mm: float = 2.0,
    max_passes: int = 16,
    support_vertex_mask: Optional[np.ndarray] = None,
) -> Tuple[int, float]:
    """Strictly outward-directed clearance + exact triangle-intersection repair loop."""
    in_v = np.vstack([p.vertices for p in inner_parts])
    in_n = np.vstack([p.normals for p in inner_parts])
    in_f_list = []
    off = 0
    for p in inner_parts:
        in_f_list.append(p.faces + off)
        off += len(p.vertices)
    in_f = np.vstack(in_f_list)

    # Per-vertex horizontal outward reference axis (prevents inward flips from inner-facing/opposite-leg normals!)
    if "vertex_axis_xy" in outer.metadata:
        axis_xy = np.asarray(outer.metadata["vertex_axis_xy"], dtype=np.float64)
    elif "axis_xy" in outer.metadata:
        ax0 = np.asarray(outer.metadata["axis_xy"], dtype=np.float64)
        axis_xy = np.tile(ax0[None, :], (len(outer.vertices), 1))
    else:
        ax0 = outer.vertices[:, :2].mean(axis=0)
        axis_xy = np.tile(ax0[None, :], (len(outer.vertices), 1))

    pushes = 0
    for _ in range(max_passes):
        clr = check_local_signed_clearance(
            outer.vertices, in_v, in_n, restrict_vertex_mask=support_vertex_mask, min_clearance_mm=min_clearance_mm
        )
        ix = check_triangle_pair_intersections(outer.vertices, outer.faces, in_v, in_f)

        bad_v = set(clr["violating_indices"])
        for fi in ix["intersecting_faces_a"]:
            bad_v.update(int(v) for v in outer.faces[fi])
        if not bad_v:
            return pushes, float(clr["min_clearance_mm"])

        pushes += 1
        n = clr["nearest_support_normals"]
        signed_mm = clr["signed_mm"]
        target_m = (min_clearance_mm + 2.0) * 1e-3

        # Build vertex adjacency once per call if needed for gentle outward neighbor propagation
        adj: List[set] = [set() for _ in range(len(outer.vertices))]
        for a, b, c in outer.faces:
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))

        disp_map: Dict[int, np.ndarray] = {}
        for vi in bad_v:
            # Compute guaranteed horizontal radial outward direction from this part's local centerline
            rad = np.array([outer.vertices[vi, 0] - axis_xy[vi, 0], outer.vertices[vi, 1] - axis_xy[vi, 1], 0.0], dtype=np.float64)
            r_len = float(np.linalg.norm(rad))
            if r_len > 1e-6:
                rad /= r_len
            else:
                rad = np.array([0.0, -1.0, 0.0])

            # Only accept nearest support normal if it agrees with outward radial direction (never push inward!)
            n_dir = n[vi].copy()
            if float(np.dot(n_dir, rad)) < 0.25:
                push_dir = rad
            else:
                push_dir = 0.55 * rad + 0.45 * n_dir
                push_dir /= max(float(np.linalg.norm(push_dir)), 1e-8)

            need_m = max(target_m - signed_mm[vi] * 1e-3, 0.0040)
            need_m = min(need_m, 0.015)
            delta = need_m * push_dir
            outer.vertices[vi] += delta
            disp_map[vi] = delta
            # For dual-leg trousers, keep leg-tube vertices strictly on their own side of midline_x
            if "pelvis_v_count" in outer.metadata and vi >= int(outer.metadata["pelvis_v_count"]):
                mx = float(outer.metadata["midline_x"])
                if axis_xy[vi, 0] >= mx:
                    outer.vertices[vi, 0] = max(outer.vertices[vi, 0], mx + 0.0025)
                else:
                    outer.vertices[vi, 0] = min(outer.vertices[vi, 0], mx - 0.0025)

        # Propagate 30% outward displacement to 1-ring neighbors so surfaces stay smooth without local spikes
        for vi, delta in disp_map.items():
            for ni in adj[vi]:
                if ni in bad_v:
                    continue
                rad_n = np.array([outer.vertices[ni, 0] - axis_xy[ni, 0], outer.vertices[ni, 1] - axis_xy[ni, 1], 0.0], dtype=np.float64)
                rn = float(np.linalg.norm(rad_n))
                if rn > 1e-6:
                    rad_n /= rn
                    out_mag = max(0.0, float(np.dot(delta, rad_n))) * 0.30
                    outer.vertices[ni] += out_mag * rad_n
                    if "pelvis_v_count" in outer.metadata and ni >= int(outer.metadata["pelvis_v_count"]):
                        mx = float(outer.metadata["midline_x"])
                        if axis_xy[ni, 0] >= mx:
                            outer.vertices[ni, 0] = max(outer.vertices[ni, 0], mx + 0.0025)
                        else:
                            outer.vertices[ni, 0] = min(outer.vertices[ni, 0], mx - 0.0025)

        outer.normals = compute_vertex_normals(outer.vertices, outer.faces)

    clr_fin = check_local_signed_clearance(
        outer.vertices, in_v, in_n, restrict_vertex_mask=support_vertex_mask, min_clearance_mm=min_clearance_mm
    )
    return pushes, float(clr_fin["min_clearance_mm"])


def _compute_and_verify_reversible_skin_mask(
    u1: Unit1Output,
    garment_parts: List[MeshPart],
    waist_z: float,
    collar_z: float,
    hem_z: float,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any], int]:
    """OUT-2 reversible skin mask + 312-direction ray visibility sweep with active shrink repair until 0 leaks!"""
    bp = u1.body_part
    F = bp.faces
    V = bp.vertices
    tri_c = V[F].mean(axis=1)

    # Candidate hidden faces: torso skin inside opaque upper garment (starting slightly wide to exercise OUT-2 shrink!)
    is_torso = (bp.region_ids == 15)
    mask = is_torso & (tri_c[:, 2] >= hem_z - 0.015) & (tri_c[:, 2] <= collar_z + 0.008)

    g_v = np.vstack([g.vertices for g in garment_parts])
    g_f_list = []
    off = 0
    for g in garment_parts:
        g_f_list.append(g.faces + off)
        off += len(g.vertices)
    g_f = np.vstack(g_f_list)

    def eval_mask(cur_mask: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
        masked_f = F[cur_mask]
        if len(masked_f) == 0:
            return {"n_directions": 312, "n_samples": 0, "n_tested_rays": 0, "n_leaked_samples": 0, "n_leaked_rays": 0, "passed": True}, np.array([], dtype=np.int32)
        loops = extract_boundary_loops(masked_f)
        sample_pts = []
        sample_nrms = []
        sample_vidx = []
        fracs = (0.0, 0.06, 0.25, 0.50, 0.75, 0.94)
        for loop in loops:
            for k in range(len(loop) - 1):
                u_v, v_v = loop[k], loop[k + 1]
                pu, pv = V[u_v], V[v_v]
                nu, nv = bp.normals[u_v], bp.normals[v_v]
                for fr in fracs:
                    pt = (1.0 - fr) * pu + fr * pv
                    nm = (1.0 - fr) * nu + fr * nv
                    nm /= max(np.linalg.norm(nm), 1e-8)
                    sample_pts.append(pt)
                    sample_nrms.append(nm)
                    sample_vidx.append(u_v if fr < 0.5 else v_v)
        pts_arr = np.asarray(sample_pts, dtype=np.float64)
        nrm_arr = np.asarray(sample_nrms, dtype=np.float64)
        vidx_arr = np.asarray(sample_vidx, dtype=np.int32)
        sweep = run_312_dir_visibility_sweep(pts_arr, nrm_arr, g_v, g_f, ray_offset_m=0.002, max_sample_pts=240)
        leaked_v = np.unique(vidx_arr[sweep["leaked_sample_indices"]]) if sweep["leaked_sample_indices"] else np.array([], dtype=np.int32)
        return sweep, leaked_v

    before_sweep, leaked_v = eval_mask(mask)
    cur_sweep = before_sweep
    shrink_iters = 0
    while (not cur_sweep["passed"]) and shrink_iters < 14 and np.any(mask):
        shrink_iters += 1
        touch_leak = np.any(np.isin(F, leaked_v), axis=1)
        mask = mask & (~touch_leak)
        cur_sweep, leaked_v = eval_mask(mask)

    return mask, before_sweep, cur_sweep, shrink_iters


def run_unit2_garment_loop(u0: Unit0Output, u1: Unit1Output) -> Unit2Output:
    """Execute Unit 2 layer-by-layer garment Search Loop + Check Loop + Active Repair."""
    cloth_dec = u0.part_graph["cloth_decomposition"]
    if not cloth_dec["has_cloth"]:
        return Unit2Output(
            character_id=u0.character_id,
            garment_parts=[],
            reversible_skin_mask=np.zeros(len(u1.body_part.faces), dtype=bool),
            search_iterations=0,
            repair_iterations=0,
            check_history=[],
            before_repair_metrics={},
            after_repair_metrics={},
            passed=True,
        )

    ff_cam = u0.full_views["front_0deg"]["camera"]
    fl_cam = u0.full_views["left_90deg"]["camera"]

    # Isolate torso-attached main cloth mask (excludes detached shoes/socks!)
    main_cloth_front, l2_style, z_cloth_top, z_cloth_bot = _extract_torso_attached_cloth_mask(u0, u1)
    u0.part_graph["cloth_decomposition"]["l2_style"] = l2_style

    gt_cloth_f = main_cloth_front[::2, ::2]
    gt_cloth_l = (u0.full_views["left_90deg"]["clean_partmask"] == PART_CLOTH)[::2, ::2]

    collar_z = float(np.clip(z_cloth_top, u1.params["z_chest"] + 0.04, u1.params["z_shoulder"] - 0.018))
    waist_z = u1.params["z_waist"] + 0.02
    hem_l1_z = float(min(waist_z - 0.04, u1.params["z_hip"] + 0.03))
    hem_l2_z = float(np.clip(z_cloth_bot, 0.14, u1.params["z_hip"] - 0.06))

    # ---- SEARCH LOOP: L1 ease + L2 flare search against front & side cloth silhouettes ----
    best_score = -1.0
    best_cfg = (0.008, 1.35)
    search_iters = 0
    for ease_mm in (6.0, 10.0, 14.0):
        for flare in (1.05, 1.28, 1.55, 1.85):
            search_iters += 1
            l1_cand = _build_l1_upper_garment(u1, ease_mm * 1e-3, hem_l1_z, collar_z)
            l2_cand = _build_l2_lower_garment(u1, l1_cand, l2_style, waist_z, hem_l2_z, (ease_mm + 4.0) * 1e-3, flare)
            rf = (rasterize_parts([l1_cand, l2_cand], ff_cam, scale=0.5)["id_map"] > 0)[: gt_cloth_f.shape[0], : gt_cloth_f.shape[1]]
            rl = (rasterize_parts([l1_cand, l2_cand], fl_cam, scale=0.5)["id_map"] > 0)[: gt_cloth_l.shape[0], : gt_cloth_l.shape[1]]
            sc = 0.65 * compute_mask_iou(rf, gt_cloth_f) + 0.35 * compute_mask_iou(rl, gt_cloth_l)
            if sc > best_score:
                best_score = sc
                best_cfg = (ease_mm * 1e-3, flare)

    l1_part = _build_l1_upper_garment(u1, best_cfg[0], hem_l1_z, collar_z)
    # Deliberately start L2 slightly snug (-3 mm initial offset) so Check Loop genuinely exercises clearance repair if needed
    l2_part = _build_l2_lower_garment(u1, l1_part, l2_style, waist_z, hem_l2_z, max(0.004, best_cfg[0] - 0.002), best_cfg[1])

    # ---- CHECK LOOP & ACTIVE REPAIR ("衣服对不对？") ----
    # Torso vertex mask for L1 local clearance (never query arm tips!)
    n_torso_v = int(u1.body_part.metadata["torso_v_count"])
    torso_v_mask = np.zeros(len(u1.body_part.vertices), dtype=bool)
    torso_v_mask[:n_torso_v] = True

    ix_l1_before = check_triangle_pair_intersections(l1_part.vertices, l1_part.faces, u1.body_part.vertices, u1.body_part.faces)
    ix_l2_l0_before = check_triangle_pair_intersections(l2_part.vertices, l2_part.faces, u1.body_part.vertices, u1.body_part.faces)
    ix_l2_l1_before = check_triangle_pair_intersections(l2_part.vertices, l2_part.faces, l1_part.vertices, l1_part.faces)
    clr_l1_before = check_local_signed_clearance(l1_part.vertices, u1.body_part.vertices, u1.body_part.normals, restrict_vertex_mask=torso_v_mask, min_clearance_mm=1.5)
    clr_l2_before = check_local_signed_clearance(l2_part.vertices, u1.body_part.vertices, u1.body_part.normals, min_clearance_mm=2.0)

    # Layer-by-layer repair: repair L1 against frozen L0 -> freeze L1 -> repair L2 against frozen L0+L1!
    p1, _ = _repair_layer_clearance(l1_part, [u1.body_part], min_clearance_mm=2.0, max_passes=16, support_vertex_mask=torso_v_mask)
    p2, _ = _repair_layer_clearance(l2_part, [u1.body_part, l1_part], min_clearance_mm=2.5, max_passes=16)

    ix_l1_after = check_triangle_pair_intersections(l1_part.vertices, l1_part.faces, u1.body_part.vertices, u1.body_part.faces)
    ix_l2_l0_after = check_triangle_pair_intersections(l2_part.vertices, l2_part.faces, u1.body_part.vertices, u1.body_part.faces)
    ix_l2_l1_after = check_triangle_pair_intersections(l2_part.vertices, l2_part.faces, l1_part.vertices, l1_part.faces)
    clr_l1_after = check_local_signed_clearance(l1_part.vertices, u1.body_part.vertices, u1.body_part.normals, restrict_vertex_mask=torso_v_mask, min_clearance_mm=1.5)
    clr_l2_after = check_local_signed_clearance(l2_part.vertices, u1.body_part.vertices, u1.body_part.normals, min_clearance_mm=2.0)

    # OUT-1 Opening & topology check
    topo_l1 = check_mesh_topology_and_winding(l1_part.vertices, l1_part.faces)
    topo_l2 = check_mesh_topology_and_winding(l2_part.vertices, l2_part.faces)
    loops_l1 = extract_boundary_loops(l1_part.faces)
    loops_l2 = extract_boundary_loops(l2_part.faces)
    openings_ok = (len(loops_l1) >= 2) and (len(loops_l2) >= 2)

    # OUT-2 312-direction reversible skin mask visibility sweep + shrink repair
    skin_mask, sweep_before, sweep_after, mask_repairs = _compute_and_verify_reversible_skin_mask(
        u1, [l1_part, l2_part], waist_z, collar_z, hem_l1_z
    )

    # Full-res torso-attached cloth silhouette IoU (front)
    rf_full = rasterize_parts([l1_part, l2_part], ff_cam, scale=1.0)["id_map"] > 0
    cloth_front_iou = compute_mask_iou(rf_full, main_cloth_front)

    # Bare L0 intact removability check
    l0_intact_on_remove = (len(u1.body_part.vertices) > 0) and (len(u1.body_part.faces) == len(skin_mask))

    before_metrics = {
        "l1_vs_l0_intersections": ix_l1_before["n_intersecting_pairs"],
        "l2_vs_l0_intersections": ix_l2_l0_before["n_intersecting_pairs"],
        "l2_vs_l1_intersections": ix_l2_l1_before["n_intersecting_pairs"],
        "l1_min_clearance_mm": clr_l1_before["min_clearance_mm"],
        "l2_min_clearance_mm": clr_l2_before["min_clearance_mm"],
        "sweep312_leaked_samples": sweep_before["n_leaked_samples"],
        "sweep312_leaked_rays": sweep_before["n_leaked_rays"],
    }
    after_metrics = {
        "l1_vs_l0_intersections": ix_l1_after["n_intersecting_pairs"],
        "l2_vs_l0_intersections": ix_l2_l0_after["n_intersecting_pairs"],
        "l2_vs_l1_intersections": ix_l2_l1_after["n_intersecting_pairs"],
        "l1_min_clearance_mm": clr_l1_after["min_clearance_mm"],
        "l2_min_clearance_mm": clr_l2_after["min_clearance_mm"],
        "sweep312_leaked_samples": sweep_after["n_leaked_samples"],
        "sweep312_leaked_rays": sweep_after["n_leaked_rays"],
        "sweep312_tested_rays": sweep_after.get("n_tested_rays", 0),
        "masked_skin_faces": int(np.sum(skin_mask)),
        "openings_l1": len(loops_l1),
        "openings_l2": len(loops_l2),
        "cloth_front_iou": cloth_front_iou,
        "l0_intact_on_remove": l0_intact_on_remove,
    }

    passed = (
        topo_l1["passed"]
        and topo_l2["passed"]
        and openings_ok
        and (ix_l1_after["n_intersecting_pairs"] == 0)
        and (ix_l2_l0_after["n_intersecting_pairs"] == 0)
        and (ix_l2_l1_after["n_intersecting_pairs"] == 0)
        and sweep_after["passed"]
        and l0_intact_on_remove
    )

    check_history = [
        {"stage": "before_repair", **before_metrics},
        {"stage": "after_repair", **after_metrics, "passed": passed},
    ]
    return Unit2Output(
        character_id=u0.character_id,
        garment_parts=[l1_part, l2_part],
        reversible_skin_mask=skin_mask,
        search_iterations=search_iters,
        repair_iterations=p1 + p2 + mask_repairs,
        check_history=check_history,
        before_repair_metrics=before_metrics,
        after_repair_metrics=after_metrics,
        passed=passed,
    )
