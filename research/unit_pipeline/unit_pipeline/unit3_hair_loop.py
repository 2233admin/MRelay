"""Unit 3 (v2.1): L4 Stylized Anime Hair Unit — Hood-First + Cut-Below + Breakout-Lobes.

Combines:
  - @kensyouen_Y (腱鞘炎と戦うデザイナー) workflow:
      1. Form-first 3D hair envelope ('form' ruler derived from occlusion-aware 5-view visual hull)
      2. Continuous smooth upper hood dome ('hood') with grooves deepening toward the cut edge
      3. '板ポリ' front bangs + layered cheek/back locks cut below the hood and extruded to sharp blades
      4. Per-mass outer normal-proxy shell transfer ('外側の方線用メッシュ転写') unifying NPR shading
  - toyxyz/Anime-Character-AI-Guide (HAIR-0 .. HAIR-4):
      1. Watertight rim-tucked scalp backing strictly excluding ears (HAIR-0, strict 0 px HAIR-3)
      2. Parallel-transport minimal-rotation two-border blade lofting with off-center ridge (HAIR-2)
      3. Unfiltered Flat-ID 18-camera exact Z-buffer scalp-exposure sweep + active repair (HAIR-3)
      4. UV-anchored eye-through-hair translucency mask (HAIR-4)
  - Geodesic Breakout-Tail Sculptor:
      Automatically detects posterior/lateral ponytails and flaring twintails/side-tails outside the
      primary hood via 3D connected components + gravity-aware upper-root BFS geodesic spine
      extraction, lofting bundled HAIR-2 parallel-transport blade locks along each curved tail arc.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
from scipy.ndimage import binary_dilation, label as nd_label
from scipy.spatial import cKDTree

from .geom_core import (
    MeshPart,
    build_camera_from_angles,
    check_local_signed_clearance,
    check_mesh_topology_and_winding,
    check_triangle_pair_intersections,
    compute_mask_iou,
    compute_vertex_normals,
    project_points_ortho,
    quads_to_tris,
    rasterize_parts,
)
from .unit0_decomposer import PART_HAIR, Unit0Output, VIEWS_5
from .unit1_body_loop import REG_FACE_SKIN, REG_SCALP, Unit1Output


PART_HAIR_SCALP = 31
PART_HAIR_BANGS = 32
PART_HAIR_SIDE = 33
PART_HAIR_BACK = 34
PART_HAIR_CROWN = 35
PART_HAIR_TAIL = 36


@dataclass
class Unit3Output:
    character_id: str
    hair_parts: List[MeshPart]
    normal_proxy_center: np.ndarray
    normal_proxy_radii: np.ndarray
    search_iterations: int
    repair_iterations: int
    before_repair_metrics: Dict[str, Any]
    after_repair_metrics: Dict[str, Any]
    normal_ablation: Dict[str, float]
    hair4_eye_mask_strength: float
    passed: bool


# ---------------------------------------------------------------------------
# Sub-3A: Watertight Rim-Tucked Scalp Backing (Strict 0 px HAIR-3)
# ---------------------------------------------------------------------------
def _build_scalp_backing(
    u1: Unit1Output,
    offset_m: float = 0.006,
    coverage_z_frac: float = 0.56,
    back_drop_z_frac: float = 0.08,
    extend_rings: int = 0,
    skirt_border: bool = False,
) -> MeshPart:
    """Sub-3A: Opaque scalp backing strictly derived from L0 skull patch (explicitly excluding ears).

    Always covers 100% of protected REG_SCALP faces (never clipped by z_chin floor), resolves any
    pinch boundary vertices so every boundary loop is simple (degree 2), and stitches a watertight
    manifold rim-tuck wall from the raised outer boundary directly into the skull so zero grazing
    cameras (-15 deg rear nape to +55 deg crown) can ever see exposed REG_SCALP.
    """
    hp = u1.head_part
    p = u1.params
    z_chin = float(p["z_chin"])
    head_h = float(p["head_h"])
    cy = float(p["head_cy"])
    head_d = float(p["head_d"])

    V = hp.vertices
    F = hp.faces
    VN = hp.normals
    tri_c = V[F].mean(axis=1)

    is_scalp_reg = hp.region_ids == REG_SCALP
    is_front = tri_c[:, 1] < cy - 0.05 * head_d
    z_thresh = np.where(is_front, z_chin + coverage_z_frac * head_h, z_chin + back_drop_z_frac * head_h)
    # Protected REG_SCALP is ALWAYS retained unconditionally; z_chin floor applies only to extra coverage
    keep_f = is_scalp_reg | ((tri_c[:, 2] >= z_thresh) & (tri_c[:, 2] >= z_chin - 0.015))

    # Expand backing by extend_rings face rings around protected REG_SCALP to seal grazing hairline & nape angles
    for _ in range(extend_rings):
        cur_verts = np.unique(F[keep_f])
        touch = np.any(np.isin(F, cur_verts), axis=1)
        is_rear_or_side = tri_c[:, 1] >= cy - 0.04 * head_d
        z_ok = (is_rear_or_side & (tri_c[:, 2] >= z_chin - 0.035)) | (tri_c[:, 2] >= z_chin - 0.010)
        not_low_face = ~(
            (hp.region_ids == REG_FACE_SKIN)
            & (tri_c[:, 2] < z_chin + 0.62 * head_h)
            & (tri_c[:, 1] < cy - 0.02 * head_d)
        )
        keep_f = keep_f | (touch & z_ok & not_low_face)

    # Eliminate any pinch boundary vertices (boundary degree > 2) by closing adjacent faces around them
    if skirt_border:
        for _ in range(3):
            sf_tmp = F[keep_f]
            if len(sf_tmp) == 0:
                break
            e01, e12, e20 = sf_tmp[:, [0, 1]], sf_tmp[:, [1, 2]], sf_tmp[:, [2, 0]]
            de = np.vstack([e01, e12, e20])
            ue = np.sort(de, axis=1)
            nm = int(F.max()) + 2
            ks = ue[:, 0].astype(np.int64) * nm + ue[:, 1].astype(np.int64)
            _, iu, cnt = np.unique(ks, return_index=True, return_counts=True)
            be = de[iu[cnt == 1]]
            if len(be) == 0:
                break
            bv_u, bv_c = np.unique(be.reshape(-1), return_counts=True)
            pinch = bv_u[bv_c > 2]
            if len(pinch) == 0:
                break
            keep_f = keep_f | np.any(np.isin(F, pinch), axis=1)

    sub_f = F[keep_f]
    uniq_v, inv = np.unique(sub_f, return_inverse=True)
    new_f = inv.reshape(-1, 3).astype(np.int32)
    n_outer = len(uniq_v)

    base_v = V[uniq_v]
    base_vn = VN[uniq_v]
    hc = np.asarray(u1.anchors_3d["head_center"], dtype=np.float64)
    rad_dir = base_v - hc[None, :]
    rad_dir /= np.maximum(np.linalg.norm(rad_dir, axis=1, keepdims=True), 1e-8)
    # At concave occiput-neck crease (dot(n, rad) < 0.45), horizontal radial (X,Y) has strictly positive
    # projection onto BOTH the upward crease normal AND the downward radial vector across el in [-15,+55]!
    horiz_dir = np.column_stack([base_v[:, 0] - hc[0], base_v[:, 1] - hc[1], np.zeros(len(base_v), dtype=np.float64)])
    h_norm = np.linalg.norm(horiz_dir, axis=1, keepdims=True)
    horiz_dir = np.where(h_norm > 1e-6, horiz_dir / np.maximum(h_norm, 1e-8), rad_dir)
    dot_rn = np.sum(base_vn * rad_dir, axis=1, keepdims=True)
    out_dir = np.where(dot_rn < 0.45, horiz_dir, base_vn)
    out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-8)
    off_scale = np.where(dot_rn < 0.45, offset_m * 1.35, offset_m)
    outer_v = base_v + off_scale * out_dir

    tucked_count = 0
    if skirt_border and len(new_f) > 0:
        e01 = new_f[:, [0, 1]]
        e12 = new_f[:, [1, 2]]
        e20 = new_f[:, [2, 0]]
        dir_edges = np.vstack([e01, e12, e20])
        undir = np.sort(dir_edges, axis=1)
        n_m = n_outer + 1
        keys = undir[:, 0].astype(np.int64) * n_m + undir[:, 1].astype(np.int64)
        _, idx_u, cnts = np.unique(keys, return_index=True, return_counts=True)
        b_edges = dir_edges[idx_u[cnts == 1]]

        if len(b_edges) > 0:
            b_verts_all = b_edges.reshape(-1)
            bv_u, bv_c = np.unique(b_verts_all, return_counts=True)
            valid_bv = set(int(v) for v, c in zip(bv_u, bv_c) if c == 2)
            clean_b_edges = np.asarray(
                [[u, v] for u, v in b_edges if int(u) in valid_bv and int(v) in valid_bv],
                dtype=np.int32,
            )
            if len(clean_b_edges) > 0:
                b_uniq = np.unique(clean_b_edges)
                tuck_map = {int(bv): n_outer + i for i, bv in enumerate(b_uniq)}
                is_front_bv = base_v[b_uniq, 1] < (cy - 0.05 * head_d)
                # Keep skirt strictly outside skull along verified out_dir (+2.5 mm rear/side, +0.6 mm front)
                tuck_off = np.where(is_front_bv, 0.0006, 0.0025)
                tuck_v = base_v[b_uniq] + tuck_off[:, None] * out_dir[b_uniq]
                tuck_v[~is_front_bv, 2] -= 0.004
                skirt_tris = []
                for u, v in clean_b_edges:
                    tu = tuck_map[int(u)]
                    tv = tuck_map[int(v)]
                    skirt_tris.append([int(v), int(u), tu])
                    skirt_tris.append([int(v), tu, tv])
                outer_v = np.vstack([outer_v, tuck_v])
                new_f = np.vstack([new_f, np.asarray(skirt_tris, dtype=np.int32)])
                tucked_count = len(b_uniq)

    new_vn = compute_vertex_normals(outer_v, new_f)
    return MeshPart(
        name="L4_hair_scalp_backing",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=outer_v,
        faces=new_f,
        normals=new_vn,
        region_ids=np.full(len(new_f), PART_HAIR_SCALP, dtype=np.int32),
        color_rgb=(78, 64, 98),
        metadata={
            "offset_mm": offset_m * 1000.0,
            "extend_rings": extend_rings,
            "skirt_border": skirt_border,
            "n_outer_verts": n_outer,
            "n_tucked_rim_verts": tucked_count,
        },
    )


# ---------------------------------------------------------------------------
# HAIR-2 Parallel-Transport Two-Border Blade Lock Lofting + Twist Metric
# ---------------------------------------------------------------------------
def _loft_thick_blade_lock(
    left_border: np.ndarray,
    right_border: np.ndarray,
    outward_hint: np.ndarray,
    ridge_height_m: float = 0.012,
    ridge_bias_u: float = 0.40,
    back_thickness_m: float = 0.005,
    taper_power: float = 1.4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """HAIR-2 two-border loft with parallel-transport minimal-rotation frame & off-center blade ridge."""
    S = len(left_border)
    centers = 0.5 * (left_border + right_border)
    T = np.zeros_like(centers)
    T[0] = centers[1] - centers[0]
    T[-1] = centers[-1] - centers[-2]
    if S > 2:
        T[1:-1] = centers[2:] - centers[:-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

    N = np.zeros_like(centers)
    W0 = right_border[0] - left_border[0]
    W0 = W0 - np.dot(W0, T[0]) * T[0]
    if np.linalg.norm(W0) < 1e-7:
        W0 = np.cross(T[0], outward_hint)
    W0 /= max(np.linalg.norm(W0), 1e-8)
    n0 = np.cross(T[0], W0)
    if np.dot(n0, outward_hint) < 0:
        n0 = -n0
    n0 /= max(np.linalg.norm(n0), 1e-8)
    N[0] = n0

    max_twist_deg = 0.0
    for i in range(1, S):
        t_prev, t_cur = T[i - 1], T[i]
        v_rot = np.cross(t_prev, t_cur)
        s_ang = float(np.linalg.norm(v_rot))
        c_ang = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        if s_ang < 1e-7:
            n_pt = N[i - 1].copy()
        else:
            axis = v_rot / s_ang
            ang = math.atan2(s_ang, c_ang)
            n_prev = N[i - 1]
            n_pt = (
                n_prev * math.cos(ang)
                + np.cross(axis, n_prev) * math.sin(ang)
                + axis * np.dot(axis, n_prev) * (1.0 - math.cos(ang))
            )
        n_pt /= max(np.linalg.norm(n_pt), 1e-8)

        Wi = right_border[i] - left_border[i]
        Wi = Wi - np.dot(Wi, t_cur) * t_cur
        n_cur = n_pt
        if np.linalg.norm(Wi) > 1e-6:
            Wi /= np.linalg.norm(Wi)
            n_geom = np.cross(t_cur, Wi)
            if np.dot(n_geom, n_pt) < 0:
                n_geom = -n_geom
            if np.linalg.norm(n_geom) > 1e-6:
                n_geom /= np.linalg.norm(n_geom)
                # Blend smoothly with parallel-transport normal to eliminate sharp twist spikes
                n_cur = 0.50 * n_geom + 0.50 * n_pt
                n_cur /= max(np.linalg.norm(n_cur), 1e-8)
        twist_ang = math.degrees(math.acos(float(np.clip(np.dot(n_pt, n_cur), -1.0, 1.0))))
        if twist_ang > max_twist_deg:
            max_twist_deg = twist_ang
        N[i] = n_cur

    verts = []
    for i in range(S):
        s_frac = i / max(S - 1, 1)
        taper = max(0.18, 1.0 - 0.80 * (s_frac ** taper_power))
        L = left_border[i].copy()
        R = right_border[i].copy()
        w_vec = R - L
        w_len = float(np.linalg.norm(w_vec))
        if w_len < 0.0025:
            w_dir = np.cross(N[i], T[i])
            if np.linalg.norm(w_dir) < 1e-6:
                w_dir = np.array([1.0, 0.0, 0.0])
            else:
                w_dir /= np.linalg.norm(w_dir)
            c_mid = 0.5 * (L + R)
            L = c_mid - 0.00125 * w_dir
            R = c_mid + 0.00125 * w_dir
        ridge_pt = (1.0 - ridge_bias_u) * L + ridge_bias_u * R + (ridge_height_m * taper) * N[i]
        back_pt = 0.5 * (L + R) - (back_thickness_m * taper) * N[i]
        verts.extend([L, ridge_pt, R, back_pt])

    V = np.asarray(verts, dtype=np.float64)
    quads = []
    for i in range(S - 1):
        b0 = i * 4
        b1 = (i + 1) * 4
        for k in range(4):
            kn = (k + 1) % 4
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    tris = quads_to_tris(np.asarray(quads, dtype=np.int32))

    tip0 = (S - 1) * 4
    caps = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [tip0 + 0, tip0 + 1, tip0 + 2],
            [tip0 + 0, tip0 + 2, tip0 + 3],
        ],
        dtype=np.int32,
    )
    F = np.vstack([tris, caps])
    cent = V[F].mean(axis=1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.mean(np.sum((cent - centers.mean(axis=0)[None, :]) * fn, axis=1)) < 0:
        F = F[:, [0, 2, 1]]
    return V, F, max_twist_deg


# ---------------------------------------------------------------------------
# Sub-3B: Body-Depth Occlusion-Aware 5-View Hair Form Ruler (OAVH-Hair)
# ---------------------------------------------------------------------------
def _scale_cam(cam: Dict[str, Any], scale: float) -> Dict[str, Any]:
    out = dict(cam)
    out["width_px"] = max(16, int(round(int(cam["width_px"]) * scale)))
    out["height_px"] = max(16, int(round(int(cam["height_px"]) * scale)))
    out["px_per_m"] = float(cam["px_per_m"]) * scale
    return out


def _build_oavh_hair_ruler(u0: Unit0Output, u1: Unit1Output) -> Dict[str, Any]:
    """Compute exact 5-view body-occlusion-aware 3D hair visual hull (Form Ruler)."""
    p = u1.params
    cx, cy = float(p["head_cx"]), float(p["head_cy"])
    z_chin = float(p["z_chin"])
    head_h = float(p["head_h"])
    head_w = float(p["head_w"])
    head_d = float(p["head_d"])
    z_pelvis = float(p.get("z_pelvis", p["z_waist"] - 0.14))
    hc = np.asarray(u1.anchors_3d["head_center"], dtype=np.float64)

    # 1. Measure ACTUAL world-space hair bounding box from 5 head views + 5 full views (NO hardcoded lower floor!)
    z_top = z_chin + head_h + 0.015
    z_bot_obs = z_chin + head_h  # initialized high so short crops ending ABOVE chin stay accurately cropped!
    half_x = 0.5 * head_w + 0.03
    half_y = 0.5 * head_d + 0.04

    for vname in VIEWS_5:
        for coll in (u0.head_views, u0.full_views):
            vd = coll[vname]
            pm = vd["partmask"]
            hm = pm == PART_HAIR
            if not np.any(hm):
                continue
            cam = vd["camera"]
            ppm = float(cam["px_per_m"])
            H, W = pm.shape
            cc = np.asarray(cam["center_xyz_m"], dtype=np.float64)
            ys, xs = np.where(hm)
            zt = float(cc[2] - (ys.min() - H * 0.5) / ppm)
            zb = float(cc[2] - (ys.max() - H * 0.5) / ppm)
            z_top = max(z_top, zt)
            z_bot_obs = min(z_bot_obs, zb)
            span = max(abs(xs.min() - W * 0.5), abs(xs.max() - W * 0.5)) / ppm
            if vname in ("front_0deg", "back_180deg"):
                half_x = max(half_x, span)
            elif vname in ("left_90deg", "right_270deg"):
                half_y = max(half_y, span)

    z_top = min(z_top, z_chin + head_h + 0.15)
    z_bot = max(z_bot_obs, z_pelvis - 0.18)
    half_x = min(half_x + 0.018, 0.36)
    half_y = min(half_y + 0.018, 0.32)

    # 2. Precompute exact Z-buffer of u1 bare body at fast scale=0.25 (upsampled to 0.5) for 4x speedup!
    z_scale = 0.25
    m_scale = 0.5
    body_parts = [u1.head_part, u1.ear_l_part, u1.ear_r_part, u1.body_part]
    view_cache: List[Dict[str, Any]] = []
    for coll_name, coll in (("head", u0.head_views), ("full", u0.full_views)):
        for vname in VIEWS_5:
            vd = coll[vname]
            cam = vd["camera"]
            scam = _scale_cam(cam, m_scale)
            rast_q = rasterize_parts(body_parts, cam, scale=z_scale, use_region_ids=True, render_rgb=False)
            zb_q = rast_q["z_buf"]
            Hs, Ws = int(scam["height_px"]), int(scam["width_px"])
            # Nearest-neighbor upsample z_buf from 0.25 -> 0.5
            yy_z = np.clip((np.arange(Hs) / max(Hs - 1, 1) * (zb_q.shape[0] - 1)).round().astype(np.int32), 0, zb_q.shape[0] - 1)
            xx_z = np.clip((np.arange(Ws) / max(Ws - 1, 1) * (zb_q.shape[1] - 1)).round().astype(np.int32), 0, zb_q.shape[1] - 1)
            z_body = zb_q[np.ix_(yy_z, xx_z)]

            pm_full = vd["partmask"]
            yy = np.clip((np.arange(Hs) / max(Hs - 1, 1) * (pm_full.shape[0] - 1)).round().astype(np.int32), 0, pm_full.shape[0] - 1)
            xx = np.clip((np.arange(Ws) / max(Ws - 1, 1) * (pm_full.shape[1] - 1)).round().astype(np.int32), 0, pm_full.shape[1] - 1)
            pm_s = pm_full[np.ix_(yy, xx)]
            # Keep head views crisp (no over-dilation); 1-px dilation on full views protects thin rat-tails
            hair_m = (pm_s == PART_HAIR)
            hair_dil = binary_dilation(hair_m, iterations=1) if coll_name == "full" else hair_m
            fg_dil = binary_dilation(pm_s > 0, iterations=1)
            fwd = np.asarray(scam["forward_vec"], dtype=np.float64)
            fwd /= max(np.linalg.norm(fwd), 1e-8)
            view_cache.append(
                {
                    "coll": coll_name,
                    "vname": vname,
                    "scam": scam,
                    "z_body": z_body,
                    "hair_dil": hair_dil,
                    "fg_dil": fg_dil,
                    "fwd": fwd,
                }
            )

    # 3. Build 3D voxel grid around the exact measured hair bounding box
    nx, ny, nz = 46, 46, 56
    xs = np.linspace(cx - half_x, cx + half_x, nx)
    ys = np.linspace(cy - half_y, cy + half_y, ny)
    zs = np.linspace(z_bot - 0.008, z_top + 0.008, nz)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dz = float(zs[1] - zs[0])
    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=1)
    alive = np.ones(len(pts), dtype=bool)
    vis_hair_hits = np.zeros(len(pts), dtype=np.int32)

    rel_hc = pts - hc[None, :]
    for vc in view_cache:
        idx_a = np.where(alive)[0]
        if len(idx_a) == 0:
            break
        p_a = pts[idx_a]
        scam = vc["scam"]
        Hs, Ws = vc["z_body"].shape
        px, py, pz = project_points_ortho(p_a, scam)
        ix = np.round(px).astype(np.int32)
        iy = np.round(py).astype(np.int32)
        in_frame = (ix >= 1) & (ix < Ws - 1) & (iy >= 1) & (iy < Hs - 1)
        if not np.any(in_frame):
            continue
        sub_idx = idx_a[in_frame]
        ix_i = ix[in_frame]
        iy_i = iy[in_frame]
        pz_i = pz[in_frame]

        ok_fg = vc["fg_dil"][iy_i, ix_i]
        zb_i = vc["z_body"][iy_i, ix_i]
        is_hair_px = vc["hair_dil"][iy_i, ix_i]
        near_side = (rel_hc[sub_idx] @ vc["fwd"]) < 0.025
        unoccluded = near_side & (pz_i < zb_i - 0.008)
        ok_hair = (~unoccluded) | is_hair_px

        # Track direct unoccluded PART_HAIR evidence (also count slightly in front of body depth + 8mm)
        direct_vis = is_hair_px & (pz_i < zb_i + 0.008)
        vis_hair_hits[sub_idx[direct_vis]] += 1

        keep = ok_fg & ok_hair
        alive[sub_idx[~keep]] = False

    # 4. Carve strictly interior skull/body solid voxels (full torso depth, no 45 mm core leak!)
    idx_a = np.where(alive)[0]
    if len(idx_a) > 0:
        p_a = pts[idx_a]
        head_tree = cKDTree(u1.head_part.vertices)
        d_h, nn_h = head_tree.query(p_a, k=1)
        signed_h = np.sum((p_a - u1.head_part.vertices[nn_h]) * u1.head_part.normals[nn_h], axis=1)
        inside_head = (d_h < 0.22) & (signed_h < 0.003)

        body_tree = cKDTree(u1.body_part.vertices)
        d_b, nn_b = body_tree.query(p_a, k=1)
        signed_b = np.sum((p_a - u1.body_part.vertices[nn_b]) * u1.body_part.normals[nn_b], axis=1)
        inside_body = (d_b < 0.25) & (signed_b < 0.005)
        alive[idx_a[inside_head | inside_body]] = False

    # 4b. Prune deep-occluded ghost voxels that were NEVER directly seen as PART_HAIR in any view
    idx_a = np.where(alive)[0]
    if len(idx_a) > 0:
        direct_idx = idx_a[vis_hair_hits[idx_a] >= 1]
        if len(direct_idx) > 0:
            vis_tree = cKDTree(pts[direct_idx])
            d_vis, _ = vis_tree.query(pts[idx_a], k=1)
            # Keep directly seen hair voxels plus up to 24 mm interior thickness behind them
            alive[idx_a[d_vis > 0.024]] = False

    vh_grid = alive.reshape(nx, ny, nz)
    vh_pts = pts[alive]

    # 5. Separate Primary Hood vs Breakout Lobes
    rx_h = 0.5 * head_w
    ry_h = 0.5 * head_d
    if len(vh_pts) > 0:
        # Use 98.5th percentile for smooth crown dome top (avoids flat plateau from horns/ribbons!)
        z_crown_actual = float(np.percentile(vh_pts[:, 2], 98.5))
        z_hair_bot_actual = max(z_bot_obs, float(np.percentile(vh_pts[:, 2], 1.0)))
    else:
        z_crown_actual = z_chin + head_h + 0.025
        z_hair_bot_actual = max(z_bot_obs, z_chin - 0.10)

    n_az_bins = 48
    n_z_bins = 40
    az_edges = np.linspace(-math.pi, math.pi, n_az_bins + 1)
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])
    z_grid_env = np.linspace(max(z_hair_bot_actual, z_pelvis - 0.12), z_crown_actual, n_z_bins)

    def _skull_r(th: float, z: float) -> float:
        if z < z_chin:
            return 0.0
        u_h = float(np.clip((z - z_chin) / max(head_h, 1e-6), 0.0, 1.0))
        c_phi = math.cos(math.asin(float(np.clip(2.0 * u_h - 1.0, -0.99, 0.99))))
        return math.hypot(rx_h * c_phi * math.sin(th), ry_h * c_phi * math.cos(th))

    if len(vh_pts) > 0:
        dx_v = vh_pts[:, 0] - cx
        dy_v = vh_pts[:, 1] - cy
        th_v = np.arctan2(dx_v, -dy_v)
        r_v = np.hypot(dx_v, dy_v)
        z_v = vh_pts[:, 2]

        r_ell_v = np.hypot(rx_h * np.sin(th_v), ry_h * np.cos(th_v))
        below_chin = np.maximum(0.0, z_chin - z_v)
        is_rear = np.abs(th_v) > math.radians(125.0)
        is_rear_curtain = np.abs(th_v) > math.radians(108.0)
        # Generous primary cap on continuous rear curtains (keeps long_straight unified); tighter behind upper skull so high ponytail pops cleanly
        r_cap = np.where(
            z_v >= z_chin - 0.025,
            r_ell_v + np.where(is_rear, 0.045, 0.056),
            r_ell_v + np.where(is_rear_curtain, 0.095, 0.068) + 0.16 * np.minimum(below_chin, 0.42),
        )
        # Detect narrow low-nape rat-tail below chin (< 60 deg total angular span -> breakout tail!)
        narrow_z_mask = np.zeros(len(vh_pts), dtype=bool)
        for zb_lo in np.arange(z_hair_bot_actual, z_chin - 0.015, 0.025):
            in_b = (z_v >= zb_lo) & (z_v < zb_lo + 0.025) & (r_v <= r_cap)
            if np.sum(in_b) > 0:
                ths_b = np.sort(th_v[in_b])
                gaps = np.diff(np.concatenate([ths_b, [ths_b[0] + 2.0 * math.pi]]))
                span_deg = math.degrees(2.0 * math.pi - float(np.max(gaps)))
                if span_deg < 60.0:
                    narrow_z_mask[in_b] = True

        in_primary_cap = (r_v <= r_cap) & (~narrow_z_mask)
        prim_grid = np.zeros_like(vh_grid)
        alive_coords = np.argwhere(vh_grid)
        prim_coords = alive_coords[in_primary_cap]
        if len(prim_coords) > 0:
            prim_grid[prim_coords[:, 0], prim_coords[:, 1], prim_coords[:, 2]] = True
            lbl_p, n_p = nd_label(prim_grid, structure=np.ones((3, 3, 3), dtype=int))
            if n_p > 1:
                comp_sizes = np.bincount(lbl_p.ravel())
                comp_sizes[0] = 0
                best_c = int(np.argmax(comp_sizes))
                prim_grid = lbl_p == best_c

        prim_pts = np.stack(
            [xs[np.where(prim_grid)[0]], ys[np.where(prim_grid)[1]], zs[np.where(prim_grid)[2]]],
            axis=1,
        )
    else:
        prim_grid = np.zeros_like(vh_grid)
        prim_pts = np.zeros((0, 3), dtype=np.float64)

    # 6. Build smoothed polar Primary Hood tables: R_env[az, z_i], present[az, z_i], z_bot_az[az]
    R_env = np.zeros((n_az_bins, n_z_bins), dtype=np.float64)
    present = np.zeros((n_az_bins, n_z_bins), dtype=bool)
    z_bot_az = np.full(n_az_bins, max(z_bot_obs, z_chin + 0.20 * head_h), dtype=np.float64)

    if len(prim_pts) > 0:
        pdx = prim_pts[:, 0] - cx
        pdy = prim_pts[:, 1] - cy
        pth = np.arctan2(pdx, -pdy)
        pr = np.hypot(pdx, pdy)
        pz = prim_pts[:, 2]
        az_idx = np.clip(np.digitize(pth, az_edges) - 1, 0, n_az_bins - 1)
        zi_idx = np.clip(
            np.round((pz - z_grid_env[0]) / max(z_grid_env[-1] - z_grid_env[0], 1e-6) * (n_z_bins - 1)).astype(np.int32),
            0,
            n_z_bins - 1,
        )
        for ai in range(n_az_bins):
            m_a = az_idx == ai
            if np.sum(m_a) < 4:
                continue
            # Use 4th percentile (robust to 1-2 stray voxels) and never go below observed PART_HAIR bottom!
            z_bot_az[ai] = max(z_bot_obs, float(np.percentile(pz[m_a], 4.0)))
            for zi in range(n_z_bins):
                m_az = m_a & (zi_idx == zi)
                if np.any(m_az):
                    present[ai, zi] = True
                    R_env[ai, zi] = float(np.percentile(pr[m_az], 92.0))

    for zi in range(n_z_bins):
        row = R_env[:, zi].copy()
        pres = present[:, zi]
        if np.any(pres):
            for ai in range(n_az_bins):
                if not pres[ai]:
                    nbrs = [row[(ai + d) % n_az_bins] for d in (-2, -1, 1, 2) if pres[(ai + d) % n_az_bins]]
                    if len(nbrs) >= 2:
                        row[ai] = float(np.mean(nbrs))
                        pres[ai] = True
            sm = row.copy()
            for ai in range(n_az_bins):
                if pres[ai]:
                    vals = [row[ai]]
                    for d in (-1, 1):
                        if pres[(ai + d) % n_az_bins]:
                            vals.append(row[(ai + d) % n_az_bins])
                    sm[ai] = float(np.mean(vals))
            R_env[:, zi] = sm
            present[:, zi] = pres

    for ai, th in enumerate(az_centers):
        for zi, zv in enumerate(z_grid_env):
            rs = _skull_r(float(th), float(zv))
            if zv >= z_chin + 0.62 * head_h:
                if R_env[ai, zi] < rs + 0.012:
                    R_env[ai, zi] = max(R_env[ai, zi], rs + 0.016)
                    present[ai, zi] = True
            elif present[ai, zi] and zv >= z_chin - 0.02:
                R_env[ai, zi] = max(R_env[ai, zi], rs + 0.010)

    z_bot_smooth = z_bot_az.copy()
    for ai, th in enumerate(az_centers):
        if abs(th) > math.radians(55.0):
            z_bot_smooth[ai] = float(
                0.25 * z_bot_az[(ai - 1) % n_az_bins]
                + 0.50 * z_bot_az[ai]
                + 0.25 * z_bot_az[(ai + 1) % n_az_bins]
            )

    # 7. Extract TRUE Breakout Lobes (strict geometric gating: posterior/lateral only, substantial protrusion!)
    # Dilate prim_grid by 2 voxels so tiny fringe bumps/collar noise never spawn fake tails
    prim_dil = binary_dilation(prim_grid, iterations=2)
    res_grid = vh_grid & (~prim_dil)
    lbl_r, n_r = nd_label(res_grid, structure=np.ones((3, 3, 3), dtype=int))
    breakout_lobes: List[Dict[str, Any]] = []
    voxel_vol_cm3 = (dx * 100.0) * (dy * 100.0) * (dz * 100.0)

    prim_tree = cKDTree(prim_pts) if len(prim_pts) > 0 else cKDTree(u1.head_part.vertices)

    for cid_r in range(1, n_r + 1):
        coords = np.argwhere(lbl_r == cid_r)
        if len(coords) < 18:
            continue
        lpts = np.stack([xs[coords[:, 0]], ys[coords[:, 1]], zs[coords[:, 2]]], axis=1)
        mean_pt = lpts.mean(axis=0)
        # NEVER spawn a breakout tail in front of the face/chin!
        if mean_pt[1] < cy - 0.010 and abs(mean_pt[0] - cx) < 0.5 * head_w + 0.035:
            continue
        bbox_span = float(np.linalg.norm(lpts.max(axis=0) - lpts.min(axis=0)))
        if bbox_span < 0.080:
            continue
        dists_to_hood, _ = prim_tree.query(lpts, k=1)
        min_d = float(dists_to_hood.min())
        if min_d > 0.095:
            continue
        is_lateral = abs(mean_pt[0] - cx) > 0.095
        is_posterior = (not is_lateral) and (mean_pt[1] > cy + 0.030)
        if not (is_lateral or is_posterior):
            continue
        # Lateral twintails must genuinely flare out substantially; slender center-back rat-tails can be compact
        if is_lateral:
            if len(coords) < 45 or float(np.percentile(dists_to_hood, 75.0)) < 0.030:
                continue
        else:
            if float(np.percentile(dists_to_hood, 75.0)) < 0.022:
                continue

        # Gravity-aware upper root selection: among voxels near the primary hood, pick the HIGHEST attachment!
        near_hood = np.where(dists_to_hood <= min_d + 0.032)[0]
        root_local = int(near_hood[np.argmax(lpts[near_hood, 2] - 0.5 * dists_to_hood[near_hood])])
        _, nn_hood_idx = prim_tree.query(lpts[root_local], k=1)
        hood_anchor = prim_pts[nn_hood_idx] if len(prim_pts) > 0 else u1.head_part.vertices[nn_hood_idx]

        # 26-neighbor voxel BFS geodesic distance from the upper root attachment
        coord_to_idx = {(int(c[0]), int(c[1]), int(c[2])): idx for idx, c in enumerate(coords)}
        geo = np.full(len(coords), -1.0, dtype=np.float64)
        geo[root_local] = 0.0
        q = deque([root_local])
        nbr_offsets = [
            (ox, oy, oz, math.sqrt((ox * dx) ** 2 + (oy * dy) ** 2 + (oz * dz) ** 2))
            for ox in (-1, 0, 1)
            for oy in (-1, 0, 1)
            for oz in (-1, 0, 1)
            if not (ox == 0 and oy == 0 and oz == 0)
        ]
        while q:
            u = q.popleft()
            cx_i, cy_i, cz_i = int(coords[u, 0]), int(coords[u, 1]), int(coords[u, 2])
            gu = geo[u]
            for ox, oy, oz, step_l in nbr_offsets:
                v = coord_to_idx.get((cx_i + ox, cy_i + oy, cz_i + oz))
                if v is not None and geo[v] < 0.0:
                    geo[v] = gu + step_l
                    q.append(v)

        max_geo = float(geo.max())
        if max_geo < 0.075:
            continue

        S = 11
        g_edges = np.linspace(0.0, max_geo + 1e-6, S + 1)
        centers, r_maj, r_min = [], [], []
        for si in range(S):
            m_s = (geo >= g_edges[si]) & (geo <= g_edges[si + 1])
            if not np.any(m_s):
                nearest = np.argsort(np.abs(geo - 0.5 * (g_edges[si] + g_edges[si + 1])))[: max(3, len(lpts) // S)]
                sp = lpts[nearest]
            else:
                sp = lpts[m_s]
            c_s = sp.mean(axis=0)
            centers.append(c_s)
            if len(sp) >= 3:
                centered = sp - c_s[None, :]
                cov = (centered.T @ centered) / max(len(sp), 1)
                evals, _ = np.linalg.eigh(cov)
                s_maj = max(0.008, float(np.sqrt(max(evals[-1], 0.0))) * 1.45)
                s_min = max(0.006, float(np.sqrt(max(evals[-2], 0.0))) * 1.35)
            else:
                s_maj, s_min = 0.011, 0.008
            r_maj.append(s_maj)
            r_min.append(s_min)

        centers_arr = np.asarray(centers, dtype=np.float64)
        centers_arr[0] = 0.72 * hood_anchor + 0.28 * centers_arr[0]
        r_maj_arr = np.asarray(r_maj, dtype=np.float64)
        r_min_arr = np.asarray(r_min, dtype=np.float64)
        for _ in range(2):
            centers_arr[1:-1] = 0.25 * centers_arr[:-2] + 0.50 * centers_arr[1:-1] + 0.25 * centers_arr[2:]
            r_maj_arr[1:-1] = 0.25 * r_maj_arr[:-2] + 0.50 * r_maj_arr[1:-1] + 0.25 * r_maj_arr[2:]
            r_min_arr[1:-1] = 0.25 * r_min_arr[:-2] + 0.50 * r_min_arr[1:-1] + 0.25 * r_min_arr[2:]

        if is_lateral:
            if float(np.percentile(r_maj_arr, 85.0)) < 0.025:
                continue
            lobe_kind = "twintail_or_sidetail"
        else:
            lobe_kind = "high_ponytail" if centers_arr[0, 2] > z_chin + 0.25 * head_h else "low_ponytail"

        breakout_lobes.append(
            {
                "kind": lobe_kind,
                "n_voxels": int(len(coords)),
                "vol_cm3": float(len(coords) * voxel_vol_cm3),
                "arc_length_m": max_geo,
                "centers": centers_arr,
                "r_maj": r_maj_arr,
                "r_min": r_min_arr,
                "mean_pt": mean_pt,
            }
        )

    breakout_lobes.sort(key=lambda d: d["n_voxels"], reverse=True)
    if breakout_lobes and breakout_lobes[0]["kind"] == "high_ponytail":
        top_n = breakout_lobes[0]["n_voxels"]
        breakout_lobes = [
            lb for lb in breakout_lobes
            if lb["kind"] == "high_ponytail" or lb["n_voxels"] >= int(0.35 * top_n)
        ]
    breakout_lobes = breakout_lobes[:3]

    # Classify overall hairstyle archetype empirically
    back_mask_az = np.abs(az_centers) > math.radians(120.0)
    mean_back_drop_mm = (z_chin - float(np.median(z_bot_smooth[back_mask_az]))) * 1000.0
    lobe_kinds = [lb["kind"] for lb in breakout_lobes]
    if lobe_kinds.count("twintail_or_sidetail") >= 2:
        archetype = "long_with_twintails" if mean_back_drop_mm > 80.0 else "twintails"
    elif "high_ponytail" in lobe_kinds:
        archetype = "high_ponytail"
    elif "low_ponytail" in lobe_kinds:
        archetype = "short_with_low_ponytail"
    elif mean_back_drop_mm < -10.0:
        archetype = "short_crop"
    elif mean_back_drop_mm < 65.0:
        archetype = "short_bob"
    else:
        archetype = "long_straight"

    return {
        "archetype": archetype,
        "z_crown_top": z_crown_actual,
        "z_hair_bot": z_hair_bot_actual,
        "az_centers": az_centers,
        "z_grid_env": z_grid_env,
        "R_env": R_env,
        "present": present,
        "z_bot_az": z_bot_smooth,
        "breakout_lobes": breakout_lobes,
        "n_vh_voxels": int(len(vh_pts)),
        "n_prim_voxels": int(len(prim_pts)),
        "mean_back_drop_mm": mean_back_drop_mm,
    }


def _query_ruler_r(ruler: Dict[str, Any], theta: float, z: float, fallback_r: float) -> float:
    az_c = ruler["az_centers"]
    zg = ruler["z_grid_env"]
    R_env = ruler["R_env"]
    pres = ruler["present"]
    n_az = len(az_c)
    n_z = len(zg)

    th = ((theta + math.pi) % (2.0 * math.pi)) - math.pi
    f_az = (th + math.pi) / (2.0 * math.pi) * n_az - 0.5
    i0 = int(math.floor(f_az)) % n_az
    i1 = (i0 + 1) % n_az
    wa = f_az - math.floor(f_az)

    f_z = (z - zg[0]) / max(zg[-1] - zg[0], 1e-6) * (n_z - 1)
    f_z = float(np.clip(f_z, 0.0, n_z - 1.0001))
    j0 = int(math.floor(f_z))
    j1 = min(n_z - 1, j0 + 1)
    wz = f_z - j0

    vals, weights = [], []
    for ii, w1 in ((i0, 1.0 - wa), (i1, wa)):
        for jj, w2 in ((j0, 1.0 - wz), (j1, wz)):
            if pres[ii, jj] and R_env[ii, jj] > 1e-4:
                vals.append(R_env[ii, jj])
                weights.append(w1 * w2)
    if not vals:
        return fallback_r
    return float(np.sum(np.asarray(vals) * np.asarray(weights)) / max(np.sum(weights), 1e-8))


def _query_ruler_zbot(ruler: Dict[str, Any], theta: float) -> float:
    az_c = ruler["az_centers"]
    zb = ruler["z_bot_az"]
    n_az = len(az_c)
    th = ((theta + math.pi) % (2.0 * math.pi)) - math.pi
    f_az = (th + math.pi) / (2.0 * math.pi) * n_az - 0.5
    i0 = int(math.floor(f_az)) % n_az
    i1 = (i0 + 1) % n_az
    wa = f_az - math.floor(f_az)
    return float((1.0 - wa) * zb[i0] + wa * zb[i1])


# ---------------------------------------------------------------------------
# Sub-3C: @kensyouen_Y Continuous Upper Hood Dome + Cut-Below Locks
# ---------------------------------------------------------------------------
def _build_hood_crown_dome(
    u1: Unit1Output,
    ruler: Dict[str, Any],
    radial_scale: float = 1.0,
    crown_z_scale: float = 1.0,
) -> MeshPart:
    """Continuous smooth upper hood dome ('hood') with natural spherical crown rounding."""
    p = u1.params
    cx, cy = float(p["head_cx"]), float(p["head_cy"])
    z_chin, head_h, head_w, head_d = float(p["z_chin"]), float(p["head_h"]), float(p["head_w"]), float(p["head_d"])

    z_skull_top = z_chin + head_h
    crown_over = float(np.clip((ruler["z_crown_top"] - z_skull_top) * crown_z_scale, 0.014, 0.075))
    z_apex = z_skull_top + crown_over

    n_az = 36
    n_lat = 10
    thetas = np.linspace(-math.pi, math.pi, n_az, endpoint=False)

    z_cut = np.zeros(n_az, dtype=np.float64)
    for ai, th in enumerate(thetas):
        zb_r = _query_ruler_zbot(ruler, float(th))
        if abs(th) <= math.radians(58.0):
            target_cut = z_chin + 0.70 * head_h
        else:
            blend = min(1.0, (abs(th) - math.radians(58.0)) / math.radians(30.0))
            target_cut = (1.0 - blend) * (z_chin + 0.70 * head_h) + blend * (z_chin + 0.30 * head_h)
        z_cut[ai] = max(target_cut, zb_r + 0.016)
        z_cut[ai] = min(z_cut[ai], z_apex - 0.045)

    out_verts = [[cx, cy, z_apex]]
    in_verts = [[cx, cy, max(z_skull_top + 0.008, z_apex - 0.016)]]

    for li in range(1, n_lat + 1):
        u = li / n_lat  # 0 (apex) -> 1 (cut rim)
        v_curve = 1.0 - math.cos(0.5 * math.pi * u)
        # Smooth spherical crown cap taper prevents boxy flat top plateaus (e.g. Anima_SampleB)!
        dome_profile = math.sin(0.5 * math.pi * min(1.0, u / 0.55))
        for ai, th in enumerate(thetas):
            z = z_apex - (z_apex - z_cut[ai]) * v_curve
            u_h = float(np.clip((z - z_chin) / max(head_h, 1e-6), 0.05, 0.995))
            c_phi = math.cos(math.asin(float(np.clip(2.0 * u_h - 1.0, -0.99, 0.99))))
            r_skull = math.hypot(0.5 * head_w * c_phi * math.sin(th), 0.5 * head_d * c_phi * math.cos(th))

            r_equator = math.hypot((0.5 * head_w + 0.022) * math.sin(th), (0.5 * head_d + 0.022) * math.cos(th))
            r_dome_fb = r_equator * dome_profile

            r_q = _query_ruler_r(ruler, float(th), z, r_dome_fb) * radial_scale
            # Near apex (u < 0.45), constrain radius smoothly by spherical dome_profile so crown stays naturally rounded
            r_target = min(r_q, r_dome_fb * 1.18) if u < 0.45 else r_q
            if u < 0.30:
                blend_a = u / 0.30
                r_target = (1.0 - blend_a) * r_dome_fb + blend_a * r_target

            groove = -0.0022 * (u ** 2.0) * abs(math.sin(0.5 * 14.0 * th))
            r_out = max(r_skull + 0.011, r_target + groove)
            r_out = min(r_out, r_skull + 0.075)
            r_in = max(r_skull + 0.006, r_out - 0.012)

            st, ct = math.sin(th), math.cos(th)
            out_verts.append([cx + r_out * st, cy - r_out * ct, z])
            in_verts.append([cx + r_in * st, cy - r_in * ct, z])

    n_o = len(out_verts)
    V = np.vstack([np.asarray(out_verts, dtype=np.float64), np.asarray(in_verts, dtype=np.float64)])

    tris = []
    for ai in range(n_az):
        an = (ai + 1) % n_az
        tris.append([0, 1 + ai, 1 + an])
    for li in range(n_lat - 1):
        r0 = 1 + li * n_az
        r1 = 1 + (li + 1) * n_az
        for ai in range(n_az):
            an = (ai + 1) % n_az
            tris.append([r0 + ai, r1 + ai, r1 + an])
            tris.append([r0 + ai, r1 + an, r0 + an])

    for ai in range(n_az):
        an = (ai + 1) % n_az
        tris.append([n_o + 0, n_o + 1 + an, n_o + 1 + ai])
    for li in range(n_lat - 1):
        r0 = n_o + 1 + li * n_az
        r1 = n_o + 1 + (li + 1) * n_az
        for ai in range(n_az):
            an = (ai + 1) % n_az
            tris.append([r0 + ai, r1 + an, r1 + ai])
            tris.append([r0 + ai, r0 + an, r1 + an])

    ro_last = 1 + (n_lat - 1) * n_az
    ri_last = n_o + 1 + (n_lat - 1) * n_az
    for ai in range(n_az):
        an = (ai + 1) % n_az
        tris.append([ro_last + ai, ri_last + ai, ri_last + an])
        tris.append([ro_last + ai, ri_last + an, ro_last + an])

    F = np.asarray(tris, dtype=np.int32)
    n_outer_tris = n_az * (2 * n_lat - 1)
    cent_o = V[F[:n_outer_tris]].mean(axis=1)
    fn_o = np.cross(V[F[:n_outer_tris, 1]] - V[F[:n_outer_tris, 0]], V[F[:n_outer_tris, 2]] - V[F[:n_outer_tris, 0]])
    hc = np.array([cx, cy, z_chin + 0.55 * head_h])
    if np.mean(np.sum((cent_o - hc[None, :]) * fn_o, axis=1)) < 0:
        F = F[:, [0, 2, 1]]

    return MeshPart(
        name="L4_hair_hood_crown",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=V,
        faces=F,
        normals=compute_vertex_normals(V, F),
        region_ids=np.full(len(F), PART_HAIR_CROWN, dtype=np.int32),
        color_rgb=(85, 69, 114),
        metadata={"method": "kensyouen_hood_above_cut", "z_apex_m": z_apex},
    )


def _build_bangs_itapoly(
    u0: Unit0Output,
    u1: Unit1Output,
    ruler: Dict[str, Any],
    bangs_drop_scale: float = 1.0,
    radial_scale: float = 1.0,
) -> Tuple[MeshPart, float]:
    """Sub-3C1: @kensyouen_Y '板ポリ' Front Bangs — silhouette-driven locks cut from the hood."""
    p = u1.params
    cx, cy = float(p["head_cx"]), float(p["head_cy"])
    z_chin, head_h, head_w, head_d = float(p["z_chin"]), float(p["head_h"]), float(p["head_w"]), float(p["head_d"])
    n_clumps = int(np.clip(int(u0.part_graph["hair_decomposition"]["n_bangs_clumps"]), 6, 10))

    hf_cam = u0.head_views["front_0deg"]["camera"]
    front_pm = u0.head_views["front_0deg"]["partmask"]
    bangs_mask = u0.part_graph["hair_masks"]["bangs_mask"]
    ppm = float(hf_cam["px_per_m"])
    c_cam = np.asarray(hf_cam["center_xyz_m"], dtype=np.float64)
    W_img, H_img = int(hf_cam["width_px"]), int(hf_cam["height_px"])

    ang_edges = np.linspace(-math.radians(62.0), math.radians(62.0), n_clumps + 1)
    all_v, all_f = [], []
    v_off = 0
    max_twist = 0.0

    for ci in range(n_clumps):
        a_l, a_r = float(ang_edges[ci]), float(ang_edges[ci + 1])
        a_mid = 0.5 * (a_l + a_r)
        r_probe = _query_ruler_r(ruler, a_mid, z_chin + 0.65 * head_h, 0.5 * head_w + 0.015)
        x_world = cx + r_probe * math.sin(a_mid)
        px_col = int(np.clip(round(W_img * 0.5 + (x_world - c_cam[0]) * ppm), 0, W_img - 1))
        col_lo, col_hi = max(0, px_col - 4), min(W_img, px_col + 5)

        y_chin_px = int(np.clip(round(H_img * 0.5 - (z_chin - c_cam[2]) * ppm), 0, H_img - 1))
        y_top_px = int(np.clip(round(H_img * 0.5 - (ruler["z_crown_top"] - c_cam[2]) * ppm), 0, H_img - 1))
        band_hair = (front_pm[y_top_px:y_chin_px, col_lo:col_hi] == PART_HAIR)
        band_bangs = bangs_mask[y_top_px:y_chin_px, col_lo:col_hi]
        use_band = band_bangs if np.any(band_bangs) else band_hair

        z_tip = z_chin + 0.56 * head_h
        if np.any(use_band):
            row_has = np.any(use_band, axis=1)
            ys_true = np.where(row_has)[0]
            last_y = int(ys_true[0])
            for y_rel in ys_true[1:]:
                if int(y_rel) - last_y <= 6:
                    last_y = int(y_rel)
                else:
                    break
            z_tip = float(c_cam[2] - ((y_top_px + last_y) - H_img * 0.5) / ppm)

        z_root = min(ruler["z_crown_top"] - 0.018, z_chin + 0.94 * head_h)
        z_tip = z_root - (z_root - z_tip) * bangs_drop_scale
        z_tip = float(np.clip(z_tip, z_chin + 0.14 * head_h, z_root - 0.035))

        n_st = 8
        ts = np.linspace(0.0, 1.0, n_st)
        L_pts, R_pts = [], []
        asym = 0.16 if (ci % 2 == 0) else -0.16
        sector_hw = 0.5 * (a_r - a_l)

        for t in ts:
            z = (1.0 - t) * z_root + t * z_tip
            u_h = float(np.clip((z - z_chin) / max(head_h, 1e-6), 0.10, 0.98))
            c_phi = math.cos(math.asin(float(np.clip(2.0 * u_h - 1.0, -0.95, 0.95))))
            r_skull = math.hypot(0.5 * head_w * c_phi * math.sin(a_mid), 0.5 * head_d * c_phi * math.cos(a_mid))
            r_fb = r_skull + 0.014 * (0.6 + 0.7 * t)
            r_env = _query_ruler_r(ruler, a_mid, z, r_fb) * radial_scale
            r_cur = float(np.clip(r_env, r_skull + 0.012, r_skull + 0.040))
            if t < 0.35:
                half_span = sector_hw * 1.12
            else:
                tt = (t - 0.35) / 0.65
                half_span = sector_hw * (1.12 - 0.94 * (tt ** 1.35))
            center_a = a_mid + asym * sector_hw * (t ** 1.6)
            al_t, ar_t = center_a - half_span, center_a + half_span
            L_pts.append([cx + r_cur * math.sin(al_t), cy - r_cur * math.cos(al_t), z])
            R_pts.append([cx + r_cur * math.sin(ar_t), cy - r_cur * math.cos(ar_t), z])

        lv, lf, tw = _loft_thick_blade_lock(
            np.asarray(L_pts),
            np.asarray(R_pts),
            outward_hint=np.array([math.sin(a_mid), -math.cos(a_mid), 0.15]),
            ridge_height_m=0.0085,
            ridge_bias_u=0.38 if ci % 2 == 0 else 0.62,
            back_thickness_m=0.004,
        )
        max_twist = max(max_twist, tw)
        all_v.append(lv)
        all_f.append(lf + v_off)
        v_off += len(lv)

    V = np.vstack(all_v)
    F = np.vstack(all_f)
    part = MeshPart(
        name="L4_hair_bangs_itapoly",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=V,
        faces=F,
        normals=compute_vertex_normals(V, F),
        region_ids=np.full(len(F), PART_HAIR_BANGS, dtype=np.int32),
        color_rgb=(96, 78, 128),
        metadata={"method": "kensyouen_itapoly_edge_cut_extrude", "n_clumps": n_clumps},
    )
    return part, max_twist


def _push_pt_clear_of_body(pt: np.ndarray, body_tree: cKDTree, body_v: np.ndarray, body_vn: np.ndarray, min_clr: float = 0.018) -> np.ndarray:
    """Push a 3D lock point strictly outside u1.body_part (neck/shoulders/torso) with smooth clearance."""
    out = pt.copy()
    for _ in range(3):
        db, nnb = body_tree.query(out, k=1)
        if db >= 0.065:
            break
        q = body_v[nnb]
        n = body_vn[nnb]
        sd = float(np.dot(out - q, n))
        if sd < min_clr:
            out += (min_clr - sd + 0.002) * n
        else:
            break
    return out


def _build_side_and_back_locks(
    u1: Unit1Output,
    ruler: Dict[str, Any],
    radial_scale: float = 1.0,
) -> Tuple[MeshPart, MeshPart, float]:
    """Sub-3C2: Envelope-driven cheek/temple side locks and layered back curtain blade locks."""
    p = u1.params
    cx, cy = float(p["head_cx"]), float(p["head_cy"])
    z_chin, head_h, head_w, head_d = float(p["z_chin"]), float(p["head_h"]), float(p["head_w"]), float(p["head_d"])
    z_shoulder = float(p.get("z_shoulder", z_chin - 0.085))
    z_pelvis = float(p.get("z_pelvis", p["z_waist"] - 0.14))
    z_root_side = min(ruler["z_crown_top"] - 0.025, z_chin + 0.90 * head_h)
    z_root_back = min(ruler["z_crown_top"] - 0.022, z_chin + 0.92 * head_h)

    body_v = u1.body_part.vertices
    body_vn = u1.body_part.normals
    body_tree = cKDTree(body_v)
    ear_v = np.vstack([u1.ear_l_part.vertices, u1.ear_r_part.vertices])
    ear_vn = np.vstack([u1.ear_l_part.normals, u1.ear_r_part.normals])
    ear_tree = cKDTree(ear_v)
    max_twist = 0.0

    def _clear_ears_and_body(pt: np.ndarray, z_val: float) -> np.ndarray:
        out = pt.copy()
        if z_chin - 0.02 <= z_val <= z_chin + 0.72 * head_h:
            for _ in range(2):
                de, nne = ear_tree.query(out, k=1)
                if de >= 0.032:
                    break
                qe = ear_v[nne]
                ne = ear_vn[nne]
                sd = float(np.dot(out - qe, ne))
                if sd < 0.014:
                    # Push radially away from head axis + outward ear normal so lock wraps smoothly outside ear
                    rad_e = np.array([out[0] - cx, out[1] - cy, 0.0], dtype=np.float64)
                    rn = float(np.linalg.norm(rad_e))
                    if rn > 1e-5:
                        rad_e /= rn
                        pdir = 0.55 * ne + 0.45 * rad_e
                        pdir /= max(float(np.linalg.norm(pdir)), 1e-8)
                    else:
                        pdir = ne
                    out += (0.015 - sd) * pdir
                else:
                    break
        if z_val < z_chin + 0.025:
            out = _push_pt_clear_of_body(out, body_tree, body_v, body_vn, min_clr=0.022)
        return out

    # --- 1. Side locks (3 layered cheek/temple locks per side spanning 64°..104°) ---
    # Front cheek lock drapes gently anteriorly onto chest; lateral temple locks sweep smoothly behind T-pose shoulders!
    sv_list, sf_list = [], []
    v_off = 0
    side_specs = [
        (math.radians(66.0), math.radians(38.0), math.radians(12.5), 0.002, True),   # front face-framing lock -> anterior chest
        (math.radians(85.0), math.radians(124.0), math.radians(13.5), 0.004, False), # temple lock -> behind shoulder
        (math.radians(103.0), math.radians(136.0), math.radians(14.5), 0.005, False),# rear-ear lock -> behind shoulder
    ]
    for sgn in (+1.0, -1.0):
        for li, (ang_top_abs, ang_bot_abs, half_w, out_extra, is_anterior_drape) in enumerate(side_specs):
            th_top = sgn * ang_top_abs
            z_tip = _query_ruler_zbot(ruler, th_top)
            # For front face-framing locks, also respect front-side ruler length so they don't overshoot
            if is_anterior_drape:
                z_tip_front = _query_ruler_zbot(ruler, sgn * math.radians(48.0))
                z_tip = max(z_tip, min(z_tip_front, z_chin - 0.02))
            z_tip = min(z_tip, z_root_side - 0.040)
            z_tip = max(z_tip, z_pelvis - 0.08)

            n_st = 16 if z_tip < z_chin - 0.03 else 10
            ts = np.linspace(0.0, 1.0, n_st)
            L_pts, R_pts = [], []
            for t in ts:
                z = (1.0 - t) * z_root_side + t * z_tip
                # Smoothly drape azimuth clear of the T-pose shoulder/arm corridor below chin
                if z >= z_chin + 0.02:
                    s_drape = 0.0
                else:
                    u_d = float(np.clip((z_chin + 0.02 - z) / max(z_chin + 0.02 - (z_shoulder - 0.035), 0.05), 0.0, 1.0))
                    s_drape = u_d * u_d * (3.0 - 2.0 * u_d)  # smoothstep
                ang_cur_abs = (1.0 - s_drape) * ang_top_abs + s_drape * ang_bot_abs
                th_c = sgn * ang_cur_abs

                if z >= z_chin:
                    u_h = float(np.clip((z - z_chin) / max(head_h, 1e-6), 0.08, 0.96))
                    c_phi = math.cos(math.asin(float(np.clip(2.0 * u_h - 1.0, -0.95, 0.95))))
                    r_skull = math.hypot(0.5 * head_w * c_phi * math.sin(th_c), 0.5 * head_d * c_phi * math.cos(th_c))
                    r_fb = r_skull + 0.017 + out_extra
                    r_env = _query_ruler_r(ruler, th_c, z, r_fb) * radial_scale
                    r_cur = max(r_skull + 0.014, min(r_env, r_skull + 0.075))
                else:
                    r_fb = 0.5 * head_w * 0.96 + 0.022 + out_extra
                    r_env = _query_ruler_r(ruler, th_c, z, r_fb) * radial_scale
                    r_max_low = 0.145 if is_anterior_drape else 0.195
                    r_cur = max(0.085, min(r_env, r_max_low))

                if t < 0.30:
                    hw = half_w * 1.12
                else:
                    tt = (t - 0.30) / 0.70
                    hw = half_w * (1.12 - 0.85 * (tt ** 1.35))
                a0, a1 = th_c - hw, th_c + hw
                if a0 > a1:
                    a0, a1 = a1, a0

                pt_l = np.array([cx + r_cur * math.sin(a0), cy - r_cur * math.cos(a0), z], dtype=np.float64)
                pt_r = np.array([cx + r_cur * math.sin(a1), cy - r_cur * math.cos(a1), z], dtype=np.float64)
                pt_l = _clear_ears_and_body(pt_l, z)
                pt_r = _clear_ears_and_body(pt_r, z)
                L_pts.append(pt_l)
                R_pts.append(pt_r)

            L_arr = np.asarray(L_pts, dtype=np.float64)
            R_arr = np.asarray(R_pts, dtype=np.float64)
            # Smooth any sudden body-push step along the lock so strands drape sleekly
            for _ in range(2):
                L_arr[1:-1] = 0.25 * L_arr[:-2] + 0.50 * L_arr[1:-1] + 0.25 * L_arr[2:]
                R_arr[1:-1] = 0.25 * R_arr[:-2] + 0.50 * R_arr[1:-1] + 0.25 * R_arr[2:]
                for si_k in range(1, n_st):
                    L_arr[si_k] = _clear_ears_and_body(L_arr[si_k], float(L_arr[si_k, 2]))
                    R_arr[si_k] = _clear_ears_and_body(R_arr[si_k], float(R_arr[si_k, 2]))

            out_hint = np.array([sgn * 0.75, -0.45 if is_anterior_drape else 0.45, 0.1])
            lv, lf, tw = _loft_thick_blade_lock(
                L_arr,
                R_arr,
                outward_hint=out_hint,
                ridge_height_m=0.010,
                ridge_bias_u=0.42 if li % 2 == 0 else 0.58,
                back_thickness_m=0.0045,
            )
            max_twist = max(max_twist, tw)
            sv_list.append(lv)
            sf_list.append(lf + v_off)
            v_off += len(lv)

    side_v = np.vstack(sv_list)
    side_f = np.vstack(sf_list)
    side_part = MeshPart(
        name="L4_hair_side_locks",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=side_v,
        faces=side_f,
        normals=compute_vertex_normals(side_v, side_f),
        region_ids=np.full(len(side_f), PART_HAIR_SIDE, dtype=np.int32),
        color_rgb=(88, 72, 118),
    )

    # --- 2. Back hair curtain (11 overlapping sculpted blade locks spanning 110°..250°) ---
    bv_list, bf_list = [], []
    v_off = 0
    n_back = 11
    back_edges = np.linspace(math.radians(110.0), 2.0 * math.pi - math.radians(110.0), n_back + 1)
    for bi in range(n_back):
        a0_b, a1_b = float(back_edges[bi]), float(back_edges[bi + 1])
        amid = 0.5 * (a0_b + a1_b)
        th_wrap = ((amid + math.pi) % (2.0 * math.pi)) - math.pi
        z_tip = _query_ruler_zbot(ruler, th_wrap)
        z_tip += 0.006 * math.sin(bi * 2.1)
        z_tip = min(z_tip, z_root_back - 0.040)
        z_tip = max(z_tip, z_pelvis - 0.14)

        n_st = 14 if z_tip < z_chin - 0.04 else 10
        ts = np.linspace(0.0, 1.0, n_st)
        L_pts, R_pts = [], []
        sector_hw = 0.5 * (a1_b - a0_b)

        for t in ts:
            z = (1.0 - t) * z_root_back + t * z_tip
            if z >= z_chin:
                u_h = float(np.clip((z - z_chin) / max(head_h, 1e-6), 0.08, 0.96))
                c_phi = math.cos(math.asin(float(np.clip(2.0 * u_h - 1.0, -0.95, 0.95))))
                r_skull = math.hypot(0.5 * head_w * c_phi * math.sin(th_wrap), 0.5 * head_d * c_phi * math.cos(th_wrap))
                r_fb = r_skull + 0.018
                r_env = _query_ruler_r(ruler, th_wrap, z, r_fb) * radial_scale
                r_cur = max(r_skull + 0.012, min(r_env, r_skull + 0.090))
            else:
                r_fb = max(0.5 * head_w, 0.5 * head_d) + 0.025
                r_env = _query_ruler_r(ruler, th_wrap, z, r_fb) * radial_scale
                r_cur = max(0.082, min(r_env, 0.28))

            if t < 0.45:
                hw = sector_hw * 1.28
            else:
                tt = (t - 0.45) / 0.55
                hw = sector_hw * (1.28 - 0.80 * (tt ** 1.4))
            al, ar = amid - hw, amid + hw

            pt_l = np.array([cx + r_cur * math.sin(al), cy - r_cur * math.cos(al), z], dtype=np.float64)
            pt_r = np.array([cx + r_cur * math.sin(ar), cy - r_cur * math.cos(ar), z], dtype=np.float64)
            if z < z_chin + 0.02:
                pt_l = _push_pt_clear_of_body(pt_l, body_tree, body_v, body_vn, min_clr=0.020)
                pt_r = _push_pt_clear_of_body(pt_r, body_tree, body_v, body_vn, min_clr=0.020)
            L_pts.append(pt_l)
            R_pts.append(pt_r)

        lv, lf, tw = _loft_thick_blade_lock(
            np.asarray(L_pts),
            np.asarray(R_pts),
            outward_hint=np.array([math.sin(amid), -math.cos(amid), 0.1]),
            ridge_height_m=0.0115,
            ridge_bias_u=0.44 if bi % 2 == 0 else 0.56,
            back_thickness_m=0.0055,
        )
        max_twist = max(max_twist, tw)
        bv_list.append(lv)
        bf_list.append(lf + v_off)
        v_off += len(lv)

    back_v = np.vstack(bv_list)
    back_f = np.vstack(bf_list)
    back_part = MeshPart(
        name="L4_hair_back_mass",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=back_v,
        faces=back_f,
        normals=compute_vertex_normals(back_v, back_f),
        region_ids=np.full(len(back_f), PART_HAIR_BACK, dtype=np.int32),
        color_rgb=(82, 66, 110),
    )
    return side_part, back_part, max_twist


# ---------------------------------------------------------------------------
# Sub-3D: Geodesic Breakout-Tail Multi-Lock Sculptor (Ponytails / Twintails)
# ---------------------------------------------------------------------------
def _build_breakout_tails(
    u1: Unit1Output,
    ruler: Dict[str, Any],
    width_scale: float = 1.0,
) -> Tuple[List[MeshPart], float]:
    """Loft bundled HAIR-2 parallel-transport blade locks along each breakout lobe's geodesic spine."""
    lobes = ruler["breakout_lobes"]
    if not lobes:
        return [], 0.0

    hc = np.asarray(u1.anchors_3d["head_center"], dtype=np.float64)
    body_v = u1.body_part.vertices
    body_vn = u1.body_part.normals
    body_tree = cKDTree(body_v)
    tail_parts: List[MeshPart] = []
    max_twist = 0.0

    for li, lobe in enumerate(lobes):
        C = lobe["centers"].copy()
        r_maj = lobe["r_maj"] * width_scale
        r_min = lobe["r_min"] * width_scale
        S = len(C)
        if S < 4:
            continue

        for si in range(1, S):
            C[si] = _push_pt_clear_of_body(C[si], body_tree, body_v, body_vn, min_clr=float(r_min[si]) + 0.020)

        T = np.zeros_like(C)
        T[0] = C[1] - C[0]
        T[-1] = C[-1] - C[-2]
        T[1:-1] = C[2:] - C[:-2]
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

        out0 = C[min(2, S - 1)] - hc
        out0 = out0 - np.dot(out0, T[0]) * T[0]
        if np.linalg.norm(out0) < 1e-6:
            out0 = np.array([0.0, 1.0, 0.0])
        out0 /= np.linalg.norm(out0)

        U = np.zeros_like(C)
        W = np.zeros_like(C)
        U[0] = out0
        W[0] = np.cross(T[0], U[0])
        W[0] /= max(np.linalg.norm(W[0]), 1e-8)

        for i in range(1, S):
            t_prev, t_cur = T[i - 1], T[i]
            v_rot = np.cross(t_prev, t_cur)
            sa = float(np.linalg.norm(v_rot))
            ca = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
            if sa < 1e-7:
                u_i = U[i - 1].copy()
            else:
                ax = v_rot / sa
                ang = math.atan2(sa, ca)
                up = U[i - 1]
                u_i = up * math.cos(ang) + np.cross(ax, up) * math.sin(ang) + ax * np.dot(ax, up) * (1.0 - math.cos(ang))
            u_i = u_i - np.dot(u_i, t_cur) * t_cur
            u_i /= max(np.linalg.norm(u_i), 1e-8)
            U[i] = u_i
            w_i = np.cross(t_cur, u_i)
            w_i /= max(np.linalg.norm(w_i), 1e-8)
            W[i] = w_i

        peak_r = float(np.percentile(r_maj, 85))
        if peak_r < 0.022:
            n_strands = 1
        elif peak_r < 0.045:
            n_strands = 3
        else:
            n_strands = 5

        all_v, all_f = [], []
        v_off = 0
        if n_strands == 1:
            L_pts, R_pts = [], []
            for i in range(S):
                sf = i / max(S - 1, 1)
                hw = max(0.004, float(r_maj[i]) * (1.05 - 0.72 * (sf ** 1.5)))
                L_pts.append(_push_pt_clear_of_body(C[i] - hw * W[i], body_tree, body_v, body_vn, min_clr=0.014))
                R_pts.append(_push_pt_clear_of_body(C[i] + hw * W[i], body_tree, body_v, body_vn, min_clr=0.014))
            lv, lf, tw = _loft_thick_blade_lock(
                np.asarray(L_pts),
                np.asarray(R_pts),
                outward_hint=U[S // 2],
                ridge_height_m=max(0.007, float(np.median(r_min)) * 0.9),
                ridge_bias_u=0.45,
                back_thickness_m=max(0.004, float(np.median(r_min)) * 0.55),
            )
            max_twist = max(max_twist, tw)
            all_v.append(lv)
            all_f.append(lf)
        else:
            phi_angles = np.linspace(0.0, 2.0 * math.pi, n_strands, endpoint=False)
            sec_hw = math.pi / n_strands
            for si_s, phi in enumerate(phi_angles):
                s_end = S if (si_s % 2 == 0) else max(5, S - 1)
                L_pts, R_pts = [], []
                for i in range(s_end):
                    sf = i / max(s_end - 1, 1)
                    env_scale = (0.55 + 0.45 * min(1.0, sf / 0.18)) * (1.0 - 0.78 * (sf ** 1.7))
                    rm_a = max(0.006, float(r_maj[i]) * env_scale)
                    rm_b = max(0.005, float(r_min[i]) * env_scale)
                    dphi = sec_hw * (1.18 - 0.75 * (sf ** 1.4))
                    a_l, a_r = phi - dphi, phi + dphi
                    p_l = C[i] + rm_a * math.cos(a_l) * U[i] + rm_b * math.sin(a_l) * W[i]
                    p_r = C[i] + rm_a * math.cos(a_r) * U[i] + rm_b * math.sin(a_r) * W[i]
                    L_pts.append(_push_pt_clear_of_body(p_l, body_tree, body_v, body_vn, min_clr=0.015))
                    R_pts.append(_push_pt_clear_of_body(p_r, body_tree, body_v, body_vn, min_clr=0.015))
                out_h = math.cos(phi) * U[min(2, s_end - 1)] + math.sin(phi) * W[min(2, s_end - 1)]
                lv, lf, tw = _loft_thick_blade_lock(
                    np.asarray(L_pts),
                    np.asarray(R_pts),
                    outward_hint=out_h,
                    ridge_height_m=max(0.008, peak_r * 0.28),
                    ridge_bias_u=0.42 if si_s % 2 == 0 else 0.58,
                    back_thickness_m=max(0.004, peak_r * 0.16),
                )
                max_twist = max(max_twist, tw)
                all_v.append(lv)
                all_f.append(lf + v_off)
                v_off += len(lv)

        tv = np.vstack(all_v)
        tf = np.vstack(all_f)
        tail_parts.append(
            MeshPart(
                name=f"L4_hair_tail_{li}_{lobe['kind']}",
                layer="L4_hair",
                part_id=PART_HAIR,
                vertices=tv,
                faces=tf,
                normals=compute_vertex_normals(tv, tf),
                region_ids=np.full(len(tf), PART_HAIR_TAIL, dtype=np.int32),
                color_rgb=(76, 60, 108),
                metadata={
                    "lobe_kind": lobe["kind"],
                    "n_strands": n_strands,
                    "arc_length_mm": float(lobe["arc_length_m"] * 1000.0),
                    "spine_centers": C,
                },
            )
        )

    return tail_parts, max_twist


# ---------------------------------------------------------------------------
# Sub-3E: Per-Mass @kensyouen_Y Outer Normal-Proxy Shell Transfer
# ---------------------------------------------------------------------------
def _apply_outer_normal_proxy_transfer(
    hair_parts: List[MeshPart],
    head_center: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    primary_parts = [hp for hp in hair_parts if "tail_" not in hp.name]
    all_prim_v = np.vstack([p.vertices for p in primary_parts])
    proxy_center = np.array(
        [head_center[0], head_center[1] + 0.015, float(np.median(all_prim_v[:, 2]))],
        dtype=np.float64,
    )
    rel = all_prim_v - proxy_center[None, :]
    proxy_radii = np.maximum(np.percentile(np.abs(rel), 95, axis=0), 0.08)

    def _compute_proxy_dir(hp: MeshPart) -> np.ndarray:
        if "tail_" in hp.name and "spine_centers" in hp.metadata:
            spine = hp.metadata["spine_centers"]
            sp_tree = cKDTree(spine)
            _, nn_s = sp_tree.query(hp.vertices, k=1)
            d = hp.vertices - spine[nn_s]
            dn = np.linalg.norm(d, axis=1, keepdims=True)
            fallback = (hp.vertices - proxy_center[None, :]) / (proxy_radii[None, :] ** 2)
            pn = np.where(dn > 1e-4, d / np.maximum(dn, 1e-8), fallback)
        else:
            d = hp.vertices - proxy_center[None, :]
            pn = d / (proxy_radii[None, :] ** 2)
        pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-8)
        return pn

    for hp in hair_parts:
        raw_vn = compute_vertex_normals(hp.vertices, hp.faces)
        hp.metadata["raw_geometric_normals"] = raw_vn
        pn = _compute_proxy_dir(hp)
        hp.metadata["proxy_ref_dir"] = pn
        raw_aligned = np.where(np.sum(raw_vn * pn, axis=1, keepdims=True) >= 0.0, raw_vn, -raw_vn)
        blended = 0.85 * pn + 0.15 * raw_aligned
        blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-8)
        hp.normals = blended

    def measure_normal_metrics(use_proxy: bool) -> Tuple[float, float]:
        edge_angles = []
        outward_ok = []
        for hp in hair_parts:
            nrms = hp.normals if use_proxy else hp.metadata["raw_geometric_normals"]
            pdir = hp.metadata["proxy_ref_dir"]
            outward_ok.append(np.sum(nrms * pdir, axis=1) > 0.0)
            e0 = np.clip(np.sum(nrms[hp.faces[:, 0]] * nrms[hp.faces[:, 1]], axis=1), -1.0, 1.0)
            e1 = np.clip(np.sum(nrms[hp.faces[:, 1]] * nrms[hp.faces[:, 2]], axis=1), -1.0, 1.0)
            e2 = np.clip(np.sum(nrms[hp.faces[:, 2]] * nrms[hp.faces[:, 0]], axis=1), -1.0, 1.0)
            angs = np.degrees(np.arccos(np.concatenate([e0, e1, e2])))
            edge_angles.append(angs)
        return float(np.mean(np.concatenate(edge_angles))), float(np.mean(np.concatenate(outward_ok)) * 100.0)

    raw_jump, raw_out_pct = measure_normal_metrics(use_proxy=False)
    proxy_jump, proxy_out_pct = measure_normal_metrics(use_proxy=True)
    ablation = {
        "raw_mean_edge_normal_jump_deg": raw_jump,
        "proxy_mean_edge_normal_jump_deg": proxy_jump,
        "normal_jump_reduction_pct": (raw_jump - proxy_jump) / max(raw_jump, 1e-6) * 100.0,
        "raw_outward_facing_pct": raw_out_pct,
        "proxy_outward_facing_pct": proxy_out_pct,
    }
    return proxy_center, proxy_radii, ablation


# ---------------------------------------------------------------------------
# HAIR-3 18-Camera Exact Z-Buffer Scalp Exposure Sweep
# ---------------------------------------------------------------------------
def _run_hair3_scalp_exposure_sweep(u1: Unit1Output, hair_parts: List[MeshPart]) -> Dict[str, Any]:
    hc = u1.anchors_3d["head_center"]
    world_h = u1.params["head_h"] * 1.95
    az_list = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    el_list = [-15.0, 10.0, 55.0]

    cam_crown = build_camera_from_angles(hc, 0.0, 60.0, world_h, 96, 96)
    bare_id = rasterize_parts([u1.head_part, u1.ear_l_part, u1.ear_r_part], cam_crown, use_region_ids=True)["id_map"]
    detectable_scalp_px = int(np.sum(bare_id == REG_SCALP))

    all_parts = [u1.head_part, u1.ear_l_part, u1.ear_r_part] + hair_parts
    total_exposed = 0
    worst_view = ""
    worst_px = 0
    for el in el_list:
        for az in az_list:
            cam = build_camera_from_angles(hc, az, el, world_h, 96, 96)
            id_map = rasterize_parts(all_parts, cam, use_region_ids=True)["id_map"]
            exp_px = int(np.sum(id_map == REG_SCALP))
            total_exposed += exp_px
            if exp_px > worst_px:
                worst_px = exp_px
                worst_view = cam["view_name"]

    return {
        "n_cameras": len(az_list) * len(el_list),
        "bare_detectable_scalp_px": detectable_scalp_px,
        "total_exposed_scalp_px": total_exposed,
        "worst_view": worst_view,
        "worst_view_exposed_px": worst_px,
        "passed": (detectable_scalp_px > 0) and (total_exposed == 0),
    }


# ---------------------------------------------------------------------------
# Main Unit 3 Entry Point: Search Loop + Check Loop + Active Repair
# ---------------------------------------------------------------------------
def run_unit3_hair_loop(u0: Unit0Output, u1: Unit1Output) -> Unit3Output:
    """Execute Unit 3 v2.1 Hair Search Loop + Check Loop + Active Repair + Normal-Proxy Transfer."""
    ruler = _build_oavh_hair_ruler(u0, u1)

    cams_h = {v: u0.head_views[v]["camera"] for v in VIEWS_5}
    gt_h_half = {v: (u0.head_views[v]["partmask"] == PART_HAIR)[::2, ::2] for v in VIEWS_5}

    tail_cache: Dict[float, Tuple[List[MeshPart], float]] = {}

    def _get_tails(tw_sc: float) -> Tuple[List[MeshPart], float]:
        if tw_sc not in tail_cache:
            tail_cache[tw_sc] = _build_breakout_tails(u1, ruler, width_scale=tw_sc)
        return tail_cache[tw_sc]

    def _assemble_candidate(r_sc: float, b_sc: float, cz_sc: float, tw_sc: float, scalp_p: MeshPart):
        crown_p = _build_hood_crown_dome(u1, ruler, radial_scale=r_sc, crown_z_scale=cz_sc)
        bangs_p, tw_b = _build_bangs_itapoly(u0, u1, ruler, bangs_drop_scale=b_sc, radial_scale=r_sc)
        side_p, back_p, tw_sb = _build_side_and_back_locks(u1, ruler, radial_scale=r_sc)
        tail_ps, tw_t = _get_tails(tw_sc)
        parts = [scalp_p, crown_p, bangs_p, side_p, back_p] + [
            MeshPart(
                name=tp.name,
                layer=tp.layer,
                part_id=tp.part_id,
                vertices=tp.vertices.copy(),
                faces=tp.faces.copy(),
                normals=tp.normals.copy() if tp.normals is not None else None,
                region_ids=tp.region_ids.copy() if tp.region_ids is not None else None,
                color_rgb=tp.color_rgb,
                metadata=dict(tp.metadata),
            )
            for tp in tail_ps
        ]
        return parts, max(tw_b, tw_sb, tw_t)

    def _score_5view(parts: List[MeshPart]) -> float:
        ious = []
        for v in VIEWS_5:
            gt_m = gt_h_half[v]
            rm = rasterize_parts(parts, cams_h[v], scale=0.5)["id_map"] > 0
            h_m = min(rm.shape[0], gt_m.shape[0])
            w_m = min(rm.shape[1], gt_m.shape[1])
            ious.append(compute_mask_iou(rm[:h_m, :w_m], gt_m[:h_m, :w_m]))
        return float(np.mean(ious))

    scalp_probe = _build_scalp_backing(u1, offset_m=0.006, coverage_z_frac=0.66, back_drop_z_frac=0.20)
    best_score = -1.0
    best_cfg = (1.0, 1.0, 1.0, 1.0)
    search_iters = 0

    for r_sc in (0.95, 1.03, 1.12):
        for b_sc in (0.94, 1.04):
            search_iters += 1
            cand, _ = _assemble_candidate(r_sc, b_sc, 1.0, 1.0, scalp_probe)
            sc = _score_5view(cand)
            if sc > best_score:
                best_score = sc
                best_cfg = (r_sc, b_sc, 1.0, 1.0)

    r_best, b_best, cz_best, tw_best = best_cfg
    for cz_sc in (0.90, 1.12):
        search_iters += 1
        cand, _ = _assemble_candidate(r_best, b_best, cz_sc, tw_best, scalp_probe)
        sc = _score_5view(cand)
        if sc > best_score:
            best_score = sc
            cz_best = cz_sc
    if ruler["breakout_lobes"]:
        for tw_sc in (0.85, 1.18, 1.35):
            search_iters += 1
            cand, _ = _assemble_candidate(r_best, b_best, cz_best, tw_sc, scalp_probe)
            sc = _score_5view(cand)
            if sc > best_score:
                best_score = sc
                tw_best = tw_sc

    # Build initial hair assembly with unskirted conservative scalp backing to test HAIR-3 gate honestly
    cov_z = 0.72
    back_z = 0.28
    scalp_part = _build_scalp_backing(u1, offset_m=0.006, coverage_z_frac=cov_z, back_drop_z_frac=back_z, extend_rings=0, skirt_border=False)
    hair_parts, max_blade_twist = _assemble_candidate(r_best, b_best, cz_best, tw_best, scalp_part)

    # ---- CHECK LOOP & ACTIVE REPAIR ("头发对不对？") ----
    sweep_before = _run_hair3_scalp_exposure_sweep(u1, hair_parts)

    ear_v = np.vstack([u1.ear_l_part.vertices, u1.ear_r_part.vertices])
    ear_f = np.vstack([u1.ear_l_part.faces, u1.ear_r_part.faces + len(u1.ear_l_part.vertices)])
    face_mask_f = u1.head_part.region_ids == REG_FACE_SKIN
    face_f = u1.head_part.faces[face_mask_f]
    body_v = u1.body_part.vertices
    body_f = u1.body_part.faces

    def _count_hair_collisions(parts_list: List[MeshPart]) -> Tuple[int, int, int]:
        f_ix, e_ix, b_ix = 0, 0, 0
        for lp in parts_list[1:]:
            f_ix += check_triangle_pair_intersections(lp.vertices, lp.faces, u1.head_part.vertices, face_f)["n_intersecting_pairs"]
            e_ix += check_triangle_pair_intersections(lp.vertices, lp.faces, ear_v, ear_f)["n_intersecting_pairs"]
            b_ix += check_triangle_pair_intersections(lp.vertices, lp.faces, body_v, body_f)["n_intersecting_pairs"]
        return f_ix, e_ix, b_ix

    face_ix_before, ear_ix_before, body_ix_before = _count_hair_collisions(hair_parts)

    repair_iters = 0
    # Repair Loop 1: Eliminate exposed protected scalp via watertight rim-tucked scalp backing (HAIR-3)
    sweep_cur = sweep_before
    while (not sweep_cur["passed"]) and repair_iters < 4:
        repair_iters += 1
        cov_z = max(0.46, cov_z - 0.08)
        back_z = max(0.00, back_z - 0.12)
        scalp_part = _build_scalp_backing(
            u1,
            offset_m=0.0065,
            coverage_z_frac=cov_z,
            back_drop_z_frac=back_z,
            extend_rings=min(repair_iters, 3),
            skirt_border=True,
        )
        hair_parts[0] = scalp_part
        sweep_cur = _run_hair3_scalp_exposure_sweep(u1, hair_parts)

    # Repair Loop 2: Local outward displacement for any hair lock colliding with face skin, ears, or torso/body
    hc = np.asarray(u1.anchors_3d["head_center"], dtype=np.float64)
    body_tree = cKDTree(body_v)
    for _ in range(18):
        f_ix, e_ix, b_ix = _count_hair_collisions(hair_parts)
        if f_ix == 0 and e_ix == 0 and b_ix == 0:
            break
        repair_iters += 1
        for lp in hair_parts[1:]:
            ix_f = check_triangle_pair_intersections(lp.vertices, lp.faces, u1.head_part.vertices, face_f)
            ix_e = check_triangle_pair_intersections(lp.vertices, lp.faces, ear_v, ear_f)
            ix_b = check_triangle_pair_intersections(lp.vertices, lp.faces, body_v, body_f)
            bad_head_faces = set(ix_f["intersecting_faces_a"]) | set(ix_e["intersecting_faces_a"])
            bad_body_faces = set(ix_b["intersecting_faces_a"])

            if bad_head_faces:
                bad_v = set()
                for fi in bad_head_faces:
                    bad_v.update(int(v) for v in lp.faces[fi])
                for vi in bad_v:
                    d = lp.vertices[vi] - hc
                    d[2] *= 0.25
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-6:
                        lp.vertices[vi] += 0.009 * (d / dn)

            if bad_body_faces:
                bad_vb = set()
                for fi in bad_body_faces:
                    bad_vb.update(int(v) for v in lp.faces[fi])
                # Collect 1-ring and 2-ring neighbors for smooth shoulder-draping fairing (zero spiky wings!)
                nbr1_vb = set()
                for fi in range(len(lp.faces)):
                    f_vs = lp.faces[fi]
                    if any(int(v) in bad_vb for v in f_vs):
                        nbr1_vb.update(int(v) for v in f_vs)
                nbr2_vb = set()
                for fi in range(len(lp.faces)):
                    f_vs = lp.faces[fi]
                    if any(int(v) in nbr1_vb for v in f_vs):
                        nbr2_vb.update(int(v) for v in f_vs)
                nbr1_only = nbr1_vb - bad_vb
                nbr2_only = nbr2_vb - nbr1_vb

                def _smooth_push_dir(vi_idx: int) -> np.ndarray:
                    v_pos = lp.vertices[vi_idx]
                    _, nnb = body_tree.query(v_pos, k=1)
                    n_out = u1.body_part.normals[nnb]
                    # Bias posteriorly (+Y behind shoulder) or anteriorly (-Y in front of chest) instead of flaring along ±X arms
                    y_bias = np.array([0.0, -1.0 if v_pos[1] < (hc[1] - 0.015) else 1.0, 0.0], dtype=np.float64)
                    pdir = 0.50 * n_out + 0.50 * y_bias
                    pdir[0] *= 0.35  # damp lateral ±X wing flaring over T-pose arms
                    pn = float(np.linalg.norm(pdir))
                    return (pdir / pn) if pn > 1e-8 else n_out

                for vi in bad_vb:
                    lp.vertices[vi] += 0.0085 * _smooth_push_dir(vi)
                for vi in nbr1_only:
                    lp.vertices[vi] += 0.0045 * _smooth_push_dir(vi)
                for vi in nbr2_only:
                    lp.vertices[vi] += 0.0020 * _smooth_push_dir(vi)

    face_ix_after, ear_ix_after, body_ix_after = _count_hair_collisions(hair_parts)

    if not sweep_cur["passed"] or repair_iters > 0:
        sweep_cur = _run_hair3_scalp_exposure_sweep(u1, hair_parts)

    n_outer_scalp = int(hair_parts[0].metadata.get("n_outer_verts", len(hair_parts[0].vertices)))
    root_clr = check_local_signed_clearance(
        hair_parts[0].vertices[:n_outer_scalp],
        u1.head_part.vertices,
        u1.head_part.normals,
        min_clearance_mm=2.0,
    )

    proxy_c, proxy_r, normal_ablation = _apply_outer_normal_proxy_transfer(hair_parts, hc)

    view_ious = {}
    full_view_ious = {}
    for v in VIEWS_5:
        cam_h = u0.head_views[v]["camera"]
        pred_m = rasterize_parts(hair_parts, cam_h, scale=1.0)["id_map"] > 0
        gt_m = u0.head_views[v]["partmask"] == PART_HAIR
        view_ious[v] = compute_mask_iou(pred_m, gt_m)

        cam_f = u0.full_views[v]["camera"]
        pred_f = rasterize_parts(hair_parts, cam_f, scale=1.0)["id_map"] > 0
        gt_f = u0.full_views[v]["partmask"] == PART_HAIR
        full_view_ious[v] = compute_mask_iou(pred_f, gt_f)

    mean_5view_iou = float(np.mean(list(view_ious.values())))
    mean_full_5view_iou = float(np.mean(list(full_view_ious.values())))

    topo_ok = all(check_mesh_topology_and_winding(p.vertices, p.faces)["passed"] for p in hair_parts)
    hair4_strength = 0.45 if u0.part_graph["hair_decomposition"]["needs_hair4_translucency"] else 0.0

    before_metrics = {
        "exposed_scalp_px": sweep_before["total_exposed_scalp_px"],
        "hair_vs_face_intersections": face_ix_before,
        "hair_vs_ear_intersections": ear_ix_before,
        "hair_vs_body_intersections": body_ix_before,
    }
    after_metrics = {
        "archetype": ruler["archetype"],
        "n_breakout_lobes": len(ruler["breakout_lobes"]),
        "breakout_kinds": [lb["kind"] for lb in ruler["breakout_lobes"]],
        "exposed_scalp_px": sweep_cur["total_exposed_scalp_px"],
        "worst_view": sweep_cur["worst_view"],
        "hair_vs_face_intersections": face_ix_after,
        "hair_vs_ear_intersections": ear_ix_after,
        "hair_vs_body_intersections": body_ix_after,
        "scalp_root_min_clearance_mm": root_clr["min_clearance_mm"],
        "max_blade_twist_deg": float(max_blade_twist),
        "mean_5view_hair_iou": mean_5view_iou,
        "mean_full_5view_hair_iou": mean_full_5view_iou,
        "front_hair_iou": view_ious["front_0deg"],
        "left_hair_iou": view_ious["left_90deg"],
        "back_hair_iou": view_ious["back_180deg"],
        "right_hair_iou": view_ious["right_270deg"],
        "oblique_hair_iou": view_ious["oblique_30deg"],
        "topo_ok": topo_ok,
    }

    passed = (
        topo_ok
        and sweep_cur["passed"]
        and (face_ix_after == 0)
        and (ear_ix_after == 0)
        and (body_ix_after == 0)
    )
    return Unit3Output(
        character_id=u0.character_id,
        hair_parts=hair_parts,
        normal_proxy_center=proxy_c,
        normal_proxy_radii=proxy_r,
        search_iterations=search_iters,
        repair_iterations=repair_iters,
        before_repair_metrics=before_metrics,
        after_repair_metrics=after_metrics,
        normal_ablation=normal_ablation,
        hair4_eye_mask_strength=hair4_strength,
        passed=passed,
    )
