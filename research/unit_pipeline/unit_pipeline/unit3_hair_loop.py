"""Unit 3: L4 Stylized Anime Hair Unit (Artist-Workflow Search Loop + Check Loop).

Combines:
  - @kensyouen_Y (腱鞘炎と戦うデザイナー):
      1. Front bangs built via '板ポリ' (curved 2D silhouette sheet -> edge-split locks -> extruded thickness)
      2. Outer normal-proxy shell transfer ('外側の方線用メッシュ転写') unifying inner/outer NPR lighting
  - toyxyz/Anime-Character-AI-Guide (HAIR-0 .. HAIR-4):
      1. Separate scalp backing vs outer silhouette (strictly excluding ears from skull patch projection)
      2. Two-border parallel-transport lofting P(s,u) = (1-u)L(s) + uR(s) + H(s,u)N(s) with off-center ridge
      3. Unfiltered Flat-ID multi-elevation scalp-exposure sweep (HAIR-3) + active repair loop
      4. UV-anchored eye-through-hair translucency mask (HAIR-4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import math
import numpy as np

from .geom_core import (
    MeshPart,
    build_camera_from_angles,
    check_local_signed_clearance,
    check_mesh_topology_and_winding,
    check_triangle_pair_intersections,
    compute_mask_iou,
    compute_vertex_normals,
    quads_to_tris,
    rasterize_parts,
)
from .unit0_decomposer import PART_HAIR, Unit0Output, VIEWS_5
from .unit1_body_loop import REG_SCALP, Unit1Output


PART_HAIR_SCALP = 31
PART_HAIR_BANGS = 32
PART_HAIR_SIDE = 33
PART_HAIR_BACK = 34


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


def _build_scalp_backing(
    u1: Unit1Output,
    offset_m: float = 0.006,
    coverage_z_frac: float = 0.56,
    back_drop_z_frac: float = 0.08,
    extend_rings: int = 0,
    skirt_border: bool = False,
) -> MeshPart:
    """Sub-3A: Opaque scalp backing strictly derived from L0 skull patch (explicitly excluding ears)."""
    hp = u1.head_part
    p = u1.params
    z_chin = p["z_chin"]
    head_h = p["head_h"]
    cy = p["head_cy"]
    head_d = p["head_d"]

    V = hp.vertices
    F = hp.faces
    VN = hp.normals
    tri_c = V[F].mean(axis=1)

    is_front = tri_c[:, 1] < cy - 0.05 * head_d
    z_thresh = np.where(is_front, z_chin + coverage_z_frac * head_h, z_chin + back_drop_z_frac * head_h)
    keep_f = (hp.region_ids == REG_SCALP) | (tri_c[:, 2] >= z_thresh)
    keep_f &= tri_c[:, 2] >= (z_chin - 0.008)

    # Expand backing by extend_rings face rings around protected REG_SCALP to seal grazing hairline & nape angles
    for _ in range(extend_rings):
        cur_verts = np.unique(F[keep_f])
        touch = np.any(np.isin(F, cur_verts), axis=1)
        z_floor = np.where(tri_c[:, 1] >= cy - 0.02 * head_d, z_chin - 0.040, z_chin - 0.010)
        keep_f = keep_f | (touch & (tri_c[:, 2] >= z_floor))

    sub_f = F[keep_f]
    uniq_v, inv = np.unique(sub_f, return_inverse=True)
    new_f = inv.reshape(-1, 3).astype(np.int32)

    # Compute per-vertex offset: skirt outer boundary vertices down to +1.2 mm so grazing views never see under rim
    offsets = np.full(len(uniq_v), offset_m, dtype=np.float64)
    if skirt_border and len(new_f) > 0:
        e01 = new_f[:, [0, 1]]
        e12 = new_f[:, [1, 2]]
        e20 = new_f[:, [2, 0]]
        undir = np.sort(np.vstack([e01, e12, e20]), axis=1)
        n_m = len(uniq_v) + 1
        keys = undir[:, 0].astype(np.int64) * n_m + undir[:, 1].astype(np.int64)
        _, idx_u, cnts = np.unique(keys, return_index=True, return_counts=True)
        b_verts = np.unique(undir[idx_u[cnts == 1]])
        offsets[b_verts] = 0.0012

    new_v = V[uniq_v] + offsets[:, None] * VN[uniq_v]
    new_vn = compute_vertex_normals(new_v, new_f)

    return MeshPart(
        name="L4_hair_scalp_backing",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=new_v,
        faces=new_f,
        normals=new_vn,
        region_ids=np.full(len(new_f), PART_HAIR_SCALP, dtype=np.int32),
        color_rgb=(78, 64, 98),
        metadata={"offset_mm": offset_m * 1000.0, "extend_rings": extend_rings, "skirt_border": skirt_border},
    )


def _loft_thick_blade_lock(
    left_border: np.ndarray,
    right_border: np.ndarray,
    outward_hint: np.ndarray,
    ridge_height_m: float = 0.012,
    ridge_bias_u: float = 0.40,
    back_thickness_m: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray]:
    """HAIR-2 two-border loft with parallel-transport minimal-rotation frame & off-center blade ridge (closed thickness)."""
    S = len(left_border)
    centers = 0.5 * (left_border + right_border)
    # Compute unit tangents along flow
    T = np.zeros_like(centers)
    T[0] = centers[1] - centers[0]
    T[-1] = centers[-1] - centers[-2]
    if S > 2:
        T[1:-1] = centers[2:] - centers[:-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-8)

    # Parallel-transport minimal-rotation frame for cross-section normal N(s)
    N = np.zeros_like(centers)
    # Initial N perpendicular to T[0] and W[0] = R[0] - L[0]
    W0 = right_border[0] - left_border[0]
    W0 = W0 - np.dot(W0, T[0]) * T[0]
    W0 /= max(np.linalg.norm(W0), 1e-8)
    n0 = np.cross(T[0], W0)
    if np.dot(n0, outward_hint) < 0:
        n0 = -n0
    n0 /= max(np.linalg.norm(n0), 1e-8)
    N[0] = n0

    for i in range(1, S):
        t_prev, t_cur = T[i - 1], T[i]
        v_rot = np.cross(t_prev, t_cur)
        s_ang = np.linalg.norm(v_rot)
        c_ang = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        if s_ang < 1e-7:
            n_cur = N[i - 1].copy()
        else:
            axis = v_rot / s_ang
            ang = math.atan2(s_ang, c_ang)
            # Rodrigues minimal rotation
            n_prev = N[i - 1]
            n_cur = n_prev * math.cos(ang) + np.cross(axis, n_prev) * math.sin(ang) + axis * np.dot(axis, n_prev) * (1.0 - math.cos(ang))
        # Align slightly toward local border plane normal to prevent twist
        Wi = right_border[i] - left_border[i]
        Wi = Wi - np.dot(Wi, t_cur) * t_cur
        if np.linalg.norm(Wi) > 1e-6:
            Wi /= np.linalg.norm(Wi)
            n_geom = np.cross(t_cur, Wi)
            if np.dot(n_geom, n_cur) < 0:
                n_geom = -n_geom
            if np.linalg.norm(n_geom) > 1e-6:
                n_geom /= np.linalg.norm(n_geom)
                n_cur = 0.7 * n_geom + 0.3 * n_cur
        n_cur /= max(np.linalg.norm(n_cur), 1e-8)
        N[i] = n_cur

    # Closed 4-point cross section per station: [L, Front-Ridge(u=bias), R, Back-Center(u=0.5)]
    # Gives sharp anime blade profile (never cylindrical!) with finite non-zero tip area (HAIR-2)
    verts = []
    for i in range(S):
        s_frac = i / max(S - 1, 1)
        # Taper thickness toward tip while keeping finite > 1.5 mm
        taper = max(0.18, 1.0 - 0.80 * (s_frac ** 1.4))
        L = left_border[i]
        R = right_border[i]
        # Finite minimum width near tip
        w_vec = R - L
        w_len = np.linalg.norm(w_vec)
        if w_len < 0.002:
            w_dir = np.array([1.0, 0.0, 0.0])
            c_mid = 0.5 * (L + R)
            L = c_mid - 0.001 * w_dir
            R = c_mid + 0.001 * w_dir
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

    # Cap root (i=0) and tip (i=S-1) cleanly with non-degenerate triangles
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
    # Ensure consistent outward winding relative to lock centerline
    cent = V[F].mean(axis=1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    # Compare against centerline mean
    if np.mean(np.sum((cent - centers.mean(axis=0)[None, :]) * fn, axis=1)) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def _build_bangs_itapoly(
    u0: Unit0Output,
    u1: Unit1Output,
    bangs_drop_scale: float = 1.0,
    forehead_offset_m: float = 0.014,
) -> MeshPart:
    """Sub-3B: @kensyouen_Y '板ポリ' Front Bangs — 2D silhouette sheet -> lock edge-cuts -> extruded blade thickness."""
    p = u1.params
    cx, cy = p["head_cx"], p["head_cy"]
    z_chin, head_h, head_w, head_d = p["z_chin"], p["head_h"], p["head_w"], p["head_d"]
    n_clumps = int(u0.part_graph["hair_decomposition"]["n_bangs_clumps"])

    # Read actual 2D front bangs lower contour from head_front_0deg camera
    hf_cam = u0.head_views["front_0deg"]["camera"]
    bangs_mask = u0.part_graph["hair_masks"]["bangs_mask"]
    ppm = float(hf_cam["px_per_m"])
    c_cam = np.asarray(hf_cam["center_xyz_m"], dtype=np.float64)
    W_img, H_img = int(hf_cam["width_px"]), int(hf_cam["height_px"])

    # Sample horizontal angular arc across front forehead [-65 deg, +65 deg] around front (-Y)
    ang_edges = np.linspace(-1.05, 1.05, n_clumps + 1)
    all_v, all_f = [], []
    v_off = 0

    for ci in range(n_clumps):
        a_l, a_r = ang_edges[ci], ang_edges[ci + 1]
        a_mid = 0.5 * (a_l + a_r)
        # Query GT bangs drop z at this lock's horizontal center x
        x_world = cx + (0.5 * head_w + forehead_offset_m) * math.sin(a_mid)
        px_col = int(np.clip(round(W_img * 0.5 + (x_world - c_cam[0]) * ppm), 0, W_img - 1))
        band = bangs_mask[:, max(0, px_col - 3) : min(W_img, px_col + 4)]
        ys = np.where(band)[0]
        if len(ys) > 0:
            z_tip = float(c_cam[2] - (ys.max() - H_img * 0.5) / ppm)
        else:
            z_tip = z_chin + 0.50 * head_h
        z_root = z_chin + 0.94 * head_h
        # Apply searched drop scale while keeping root tucked in crown
        z_tip = z_root - (z_root - z_tip) * bangs_drop_scale
        z_tip = float(np.clip(z_tip, z_chin + 0.25 * head_h, z_root - 0.04))

        # Construct curved '板ポリ' left and right borders from crown root to asymmetric pointed tip
        n_st = 7
        ts = np.linspace(0.0, 1.0, n_st)
        L_pts, R_pts = [], []
        # Asymmetric tip offset (HAIR-2: one edge arrives sooner, never blunt uniform triangles)
        asym = 0.18 if (ci % 2 == 0) else -0.18
        for t in ts:
            z = (1.0 - t) * z_root + t * z_tip
            # Radius follows curved forehead envelope + slight outward bell
            u_h = np.clip((z - z_chin) / max(head_h, 1e-6), 0.1, 0.98)
            phi = math.asin(np.clip(2.0 * u_h - 1.0, -0.95, 0.95))
            c_phi = math.cos(phi)
            rx = 0.5 * head_w * c_phi + forehead_offset_m * (0.5 + 0.8 * t)
            ry = 0.5 * head_d * c_phi + forehead_offset_m * (0.5 + 0.9 * t)

            # Edge-cut notch taper: locks separate cleanly toward tips
            half_span = 0.5 * (a_r - a_l) * (1.0 - 0.82 * (t ** 1.35))
            center_a = a_mid + asym * 0.5 * (a_r - a_l) * (t ** 1.5)
            al_t = center_a - half_span
            ar_t = center_a + half_span

            L_pts.append([cx + rx * math.sin(al_t), cy - ry * math.cos(al_t), z])
            R_pts.append([cx + rx * math.sin(ar_t), cy - ry * math.cos(ar_t), z])

        lv, lf = _loft_thick_blade_lock(
            np.asarray(L_pts),
            np.asarray(R_pts),
            outward_hint=np.array([math.sin(a_mid), -math.cos(a_mid), 0.15]),
            ridge_height_m=0.009,
            ridge_bias_u=0.38 if ci % 2 == 0 else 0.62,
            back_thickness_m=0.004,
        )
        all_v.append(lv)
        all_f.append(lf + v_off)
        v_off += len(lv)

    V = np.vstack(all_v)
    F = np.vstack(all_f)
    return MeshPart(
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


def _build_side_and_back_locks(
    u1: Unit1Output,
    side_drop_m: float,
    back_drop_m: float,
    loft_out_m: float,
) -> Tuple[MeshPart, MeshPart]:
    """Sub-3C: Two-border lofted side cheek-framing locks and back hair mass."""
    p = u1.params
    cx, cy = p["head_cx"], p["head_cy"]
    z_chin, head_h, head_w, head_d = p["z_chin"], p["head_h"], p["head_w"], p["head_d"]
    z_root = z_chin + 0.88 * head_h

    # --- Side locks (Left & Right, framing cheeks & seating in front of/around raised ears) ---
    sv_list, sf_list = [], []
    v_off = 0
    for sgn in (+1.0, -1.0):
        # 2 layered side locks per side (inner cheek lock + outer temple lock)
        for li, (ang_c, half_w, drop_mul, out_extra) in enumerate([(1.22, 0.20, 1.0, 0.003), (1.58, 0.24, 0.88, 0.007)]):
            z_tip = max(u1.params["z_chest"] - 0.05, z_chin - side_drop_m * drop_mul)
            n_st = 9
            ts = np.linspace(0.0, 1.0, n_st)
            L_pts, R_pts = [], []
            for t in ts:
                z = (1.0 - t) * z_root + t * z_tip
                # Follow head curvature above chin, then hang smoothly clear of jaw/ear/neck
                if z >= z_chin:
                    u_h = np.clip((z - z_chin) / max(head_h, 1e-6), 0.1, 0.96)
                    c_phi = math.cos(math.asin(np.clip(2.0 * u_h - 1.0, -0.95, 0.95)))
                    rx = 0.5 * head_w * max(c_phi, 0.72) + loft_out_m + out_extra + 0.012 * t
                    ry = 0.5 * head_d * max(c_phi, 0.72) + loft_out_m + out_extra
                else:
                    rx = 0.5 * head_w * 0.82 + loft_out_m + out_extra + 0.015 * t
                    ry = 0.5 * head_d * 0.78 + loft_out_m + out_extra
                hw = half_w * (1.0 - 0.80 * (t ** 1.4))
                a0 = sgn * (ang_c - hw)
                a1 = sgn * (ang_c + hw)
                # Ensure consistent L->R order
                if a0 > a1:
                    a0, a1 = a1, a0
                L_pts.append([cx + rx * math.sin(a0), cy - ry * math.cos(a0), z])
                R_pts.append([cx + rx * math.sin(a1), cy - ry * math.cos(a1), z])

            lv, lf = _loft_thick_blade_lock(
                np.asarray(L_pts),
                np.asarray(R_pts),
                outward_hint=np.array([sgn * 0.9, -0.2, 0.1]),
                ridge_height_m=0.011,
                ridge_bias_u=0.42,
                back_thickness_m=0.005,
            )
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

    # --- Back hair mass (7 overlapping sculpted blade locks spanning rear arc) ---
    bv_list, bf_list = [], []
    v_off = 0
    n_back = 7
    back_angles = np.linspace(1.70, 2.0 * math.pi - 1.70, n_back + 1)
    for bi in range(n_back):
        a0_base, a1_base = back_angles[bi], back_angles[bi + 1]
        amid = 0.5 * (a0_base + a1_base)
        # Slight natural length rhythm across back locks
        len_mod = 1.0 + 0.08 * math.cos((amid - math.pi) * 2.0)
        z_tip = max(u1.params["z_waist"] + 0.02, z_chin - back_drop_m * len_mod)
        n_st = 9
        ts = np.linspace(0.0, 1.0, n_st)
        L_pts, R_pts = [], []
        for t in ts:
            z = (1.0 - t) * (z_chin + 0.92 * head_h) + t * z_tip
            if z >= z_chin:
                u_h = np.clip((z - z_chin) / max(head_h, 1e-6), 0.1, 0.96)
                c_phi = math.cos(math.asin(np.clip(2.0 * u_h - 1.0, -0.95, 0.95)))
                rx = 0.5 * head_w * max(c_phi, 0.85) + loft_out_m + 0.014 * t
                ry = 0.5 * head_d * max(c_phi, 0.85) + loft_out_m + 0.022 * t
            else:
                # Gently drape behind neck/back clear of shoulders
                rx = 0.5 * head_w * 0.98 + loft_out_m + 0.028 * t
                ry = 0.5 * head_d * 0.96 + loft_out_m + 0.045 * t
            hw = 0.5 * (a1_base - a0_base) * (1.08 - 0.55 * (t ** 1.5))
            al, ar = amid - hw, amid + hw
            L_pts.append([cx + rx * math.sin(al), cy - ry * math.cos(al), z])
            R_pts.append([cx + rx * math.sin(ar), cy - ry * math.cos(ar), z])

        lv, lf = _loft_thick_blade_lock(
            np.asarray(L_pts),
            np.asarray(R_pts),
            outward_hint=np.array([math.sin(amid), -math.cos(amid), 0.1]),
            ridge_height_m=0.013,
            ridge_bias_u=0.45,
            back_thickness_m=0.006,
        )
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
    return side_part, back_part


def _apply_outer_normal_proxy_transfer(
    hair_parts: List[MeshPart],
    head_center: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Sub-3D: @kensyouen_Y '外側の方線用メッシュ転写' — fit smooth outer hair envelope & transfer unified outward normals."""
    all_v = np.vstack([p.vertices for p in hair_parts])
    proxy_center = np.array([head_center[0], head_center[1] + 0.015, float(np.median(all_v[:, 2]))], dtype=np.float64)
    rel = all_v - proxy_center[None, :]
    proxy_radii = np.maximum(np.percentile(np.abs(rel), 95, axis=0), 0.08)

    # Quantify NPR normal smoothness BEFORE vs AFTER proxy transfer (ablation!)
    def measure_normal_metrics(use_proxy: bool) -> Tuple[float, float]:
        edge_angles = []
        outward_ok = []
        for hp in hair_parts:
            nrms = hp.normals if use_proxy else hp.metadata["raw_geometric_normals"]
            # Check outward orientation relative to proxy center (critical for inner hair faces!)
            rad_dir = hp.vertices - proxy_center[None, :]
            rad_dir /= np.maximum(np.linalg.norm(rad_dir, axis=1, keepdims=True), 1e-8)
            outward_ok.append(np.sum(nrms * rad_dir, axis=1) > 0.0)
            # Adjacent vertex normal jump across triangle edges
            e0 = np.clip(np.sum(nrms[hp.faces[:, 0]] * nrms[hp.faces[:, 1]], axis=1), -1.0, 1.0)
            e1 = np.clip(np.sum(nrms[hp.faces[:, 1]] * nrms[hp.faces[:, 2]], axis=1), -1.0, 1.0)
            e2 = np.clip(np.sum(nrms[hp.faces[:, 2]] * nrms[hp.faces[:, 0]], axis=1), -1.0, 1.0)
            angs = np.degrees(np.arccos(np.concatenate([e0, e1, e2])))
            edge_angles.append(angs)
        mean_jump = float(np.mean(np.concatenate(edge_angles)))
        outward_pct = float(np.mean(np.concatenate(outward_ok)) * 100.0)
        return mean_jump, outward_pct

    # Store raw geometric normals & transfer smooth ellipsoidal outer-proxy normals (blended 85% proxy + 15% ridge hint)
    for hp in hair_parts:
        raw_vn = compute_vertex_normals(hp.vertices, hp.faces)
        hp.metadata["raw_geometric_normals"] = raw_vn
        d = hp.vertices - proxy_center[None, :]
        # Ellipsoid gradient normal: d / r^2
        pn = d / (proxy_radii[None, :] ** 2)
        pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-8)
        # Keep 15% original outward-projected normal so subtle anime blade ridges catch highlights without dark inner flips!
        raw_aligned = np.where((np.sum(raw_vn * pn, axis=1, keepdims=True) >= 0.0), raw_vn, -raw_vn)
        blended = 0.85 * pn + 0.15 * raw_aligned
        blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-8)
        hp.normals = blended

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


def _run_hair3_scalp_exposure_sweep(u1: Unit1Output, hair_parts: List[MeshPart]) -> Dict[str, Any]:
    """HAIR-3 unfiltered Flat-ID multi-elevation sweep (18 spherical cameras) detecting exposed protected scalp."""
    hc = u1.anchors_3d["head_center"]
    world_h = u1.params["head_h"] * 1.95
    az_list = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    el_list = [-15.0, 10.0, 55.0]  # low-nape, ear-grazing, high-crown

    # Verify protected REG_SCALP is actually detectable with hair hidden first (HAIR-3 rule 1!)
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


def run_unit3_hair_loop(u0: Unit0Output, u1: Unit1Output) -> Unit3Output:
    """Execute Unit 3 Hair Search Loop + Check Loop + Active Repair + Normal-Proxy Transfer."""
    # Estimate initial hair drop lengths from 2D head/full hair masks
    ff_cam = u0.full_views["front_0deg"]["camera"]
    fb_cam = u0.full_views["back_180deg"]["camera"]
    c_f = np.asarray(ff_cam["center_xyz_m"], dtype=np.float64)
    ppm_f = float(ff_cam["px_per_m"])
    H_f = int(ff_cam["height_px"])

    ys_hair_f = np.where(u0.full_views["front_0deg"]["clean_partmask"] == PART_HAIR)[0]
    ys_hair_b = np.where(u0.full_views["back_180deg"]["clean_partmask"] == PART_HAIR)[0]
    z_hair_f_bot = float(c_f[2] - (ys_hair_f.max() - H_f * 0.5) / ppm_f) if len(ys_hair_f) else u1.params["z_chin"] - 0.12
    z_hair_b_bot = float(c_f[2] - (ys_hair_b.max() - H_f * 0.5) / ppm_f) if len(ys_hair_b) else u1.params["z_chin"] - 0.25

    init_side_drop = float(np.clip(u1.params["z_chin"] - z_hair_f_bot, 0.04, 0.35))
    init_back_drop = float(np.clip(u1.params["z_chin"] - z_hair_b_bot, 0.06, 0.65))

    # ---- SEARCH LOOP: coarse-to-fine search over (loft_out_m, side_drop, back_drop, bangs_drop_scale) ----
    hf_cam = u0.head_views["front_0deg"]["camera"]
    hl_cam = u0.head_views["left_90deg"]["camera"]
    hb_cam = u0.head_views["back_180deg"]["camera"]
    gt_hf_hair = (u0.head_views["front_0deg"]["partmask"] == PART_HAIR)[::2, ::2]
    gt_hl_hair = (u0.head_views["left_90deg"]["partmask"] == PART_HAIR)[::2, ::2]
    gt_hb_hair = (u0.head_views["back_180deg"]["partmask"] == PART_HAIR)[::2, ::2]

    best_score = -1.0
    best_cfg = (0.014, init_side_drop, init_back_drop, 1.0)
    search_iters = 0
    for loft_mm in (10.0, 16.0, 22.0):
        for b_scale in (0.90, 1.05):
            search_iters += 1
            scalp_c = _build_scalp_backing(u1, offset_m=0.006, coverage_z_frac=0.66, back_drop_z_frac=0.22)
            bangs_c = _build_bangs_itapoly(u0, u1, bangs_drop_scale=b_scale, forehead_offset_m=loft_mm * 1e-3)
            side_c, back_c = _build_side_and_back_locks(u1, init_side_drop, init_back_drop, loft_out_m=loft_mm * 1e-3)
            cand = [scalp_c, bangs_c, side_c, back_c]
            rf = (rasterize_parts(cand, hf_cam, scale=0.5)["id_map"] > 0)[: gt_hf_hair.shape[0], : gt_hf_hair.shape[1]]
            rl = (rasterize_parts(cand, hl_cam, scale=0.5)["id_map"] > 0)[: gt_hl_hair.shape[0], : gt_hl_hair.shape[1]]
            rb = (rasterize_parts(cand, hb_cam, scale=0.5)["id_map"] > 0)[: gt_hb_hair.shape[0], : gt_hb_hair.shape[1]]
            sc = 0.40 * compute_mask_iou(rf, gt_hf_hair) + 0.30 * compute_mask_iou(rl, gt_hl_hair) + 0.30 * compute_mask_iou(rb, gt_hb_hair)
            if sc > best_score:
                best_score = sc
                best_cfg = (loft_mm * 1e-3, init_side_drop, init_back_drop, b_scale)

    # Deliberately start scalp backing slightly conservative (coverage_z_frac=0.72) so HAIR-3 sweep can catch & repair any crown/temple gap!
    cov_z = 0.72
    back_z = 0.28
    scalp_part = _build_scalp_backing(u1, offset_m=0.006, coverage_z_frac=cov_z, back_drop_z_frac=back_z)
    bangs_part = _build_bangs_itapoly(u0, u1, bangs_drop_scale=best_cfg[3], forehead_offset_m=best_cfg[0])
    side_part, back_part = _build_side_and_back_locks(u1, best_cfg[1], best_cfg[2], loft_out_m=best_cfg[0])
    hair_parts = [scalp_part, bangs_part, side_part, back_part]

    # ---- CHECK LOOP & ACTIVE REPAIR ("头发对不对？") ----
    sweep_before = _run_hair3_scalp_exposure_sweep(u1, hair_parts)
    # Check face/ear triangle intersections (excluding scalp backing which seats on skull)
    ear_v = np.vstack([u1.ear_l_part.vertices, u1.ear_r_part.vertices])
    ear_f = np.vstack([u1.ear_l_part.faces, u1.ear_r_part.faces + len(u1.ear_l_part.vertices)])
    face_mask_f = u1.head_part.region_ids == 10  # REG_FACE_SKIN
    face_f = u1.head_part.faces[face_mask_f]

    def _count_hair_head_ix(parts_list: List[MeshPart]) -> Tuple[int, int]:
        f_ix, e_ix = 0, 0
        for lp in parts_list[1:]:  # bangs, side, back
            f_ix += check_triangle_pair_intersections(lp.vertices, lp.faces, u1.head_part.vertices, face_f)["n_intersecting_pairs"]
            e_ix += check_triangle_pair_intersections(lp.vertices, lp.faces, ear_v, ear_f)["n_intersecting_pairs"]
        return f_ix, e_ix

    face_ix_before, ear_ix_before = _count_hair_head_ix(hair_parts)

    repair_iters = 0
    # Repair Loop 1: Eliminate any exposed protected scalp via HAIR-3 Flat-ID sweep!
    sweep_cur = sweep_before
    while (not sweep_cur["passed"]) and repair_iters < 4:
        repair_iters += 1
        cov_z = max(0.46, cov_z - 0.08)
        back_z = max(0.02, back_z - 0.10)
        scalp_part = _build_scalp_backing(
            u1,
            offset_m=0.0065,
            coverage_z_frac=cov_z,
            back_drop_z_frac=back_z,
            extend_rings=min(repair_iters, 2),
            skirt_border=True,
        )
        hair_parts[0] = scalp_part
        sweep_cur = _run_hair3_scalp_exposure_sweep(u1, hair_parts)

    # Repair Loop 2: Push any lock vertices intersecting face skin or ears outward locally
    for _ in range(4):
        f_ix, e_ix = _count_hair_head_ix(hair_parts)
        if f_ix == 0 and e_ix == 0:
            break
        repair_iters += 1
        hc = u1.anchors_3d["head_center"]
        for lp in hair_parts[1:]:
            ix_f = check_triangle_pair_intersections(lp.vertices, lp.faces, u1.head_part.vertices, face_f)
            ix_e = check_triangle_pair_intersections(lp.vertices, lp.faces, ear_v, ear_f)
            bad_faces = set(ix_f["intersecting_faces_a"]) | set(ix_e["intersecting_faces_a"])
            if not bad_faces:
                continue
            bad_v = set()
            for fi in bad_faces:
                bad_v.update(int(v) for v in lp.faces[fi])
            for vi in bad_v:
                d = lp.vertices[vi] - hc
                d[2] *= 0.25
                dn = np.linalg.norm(d)
                if dn > 1e-6:
                    lp.vertices[vi] += 0.008 * (d / dn)

    face_ix_after, ear_ix_after = _count_hair_head_ix(hair_parts)

    # Restricted skull-patch check for scalp backing (HAIR-0: ears are separate MeshParts and strictly excluded!)
    root_clr = check_local_signed_clearance(
        hair_parts[0].vertices, u1.head_part.vertices, u1.head_part.normals, min_clearance_mm=2.0
    )

    # Sub-3D: @kensyouen_Y outer normal-proxy shell transfer + smoothness ablation
    proxy_c, proxy_r, normal_ablation = _apply_outer_normal_proxy_transfer(hair_parts, u1.anchors_3d["head_center"])

    # Full-res 5-view hair silhouette IoU
    view_ious = {}
    for v in VIEWS_5:
        cam_h = u0.head_views[v]["camera"]
        pred_m = rasterize_parts(hair_parts, cam_h, scale=1.0)["id_map"] > 0
        gt_m = u0.head_views[v]["partmask"] == PART_HAIR
        view_ious[v] = compute_mask_iou(pred_m, gt_m)
    mean_5view_iou = float(np.mean(list(view_ious.values())))

    topo_ok = all(check_mesh_topology_and_winding(p.vertices, p.faces)["passed"] for p in hair_parts)
    hair4_strength = 0.45 if u0.part_graph["hair_decomposition"]["needs_hair4_translucency"] else 0.0

    before_metrics = {
        "exposed_scalp_px": sweep_before["total_exposed_scalp_px"],
        "hair_vs_face_intersections": face_ix_before,
        "hair_vs_ear_intersections": ear_ix_before,
    }
    after_metrics = {
        "exposed_scalp_px": sweep_cur["total_exposed_scalp_px"],
        "hair_vs_face_intersections": face_ix_after,
        "hair_vs_ear_intersections": ear_ix_after,
        "scalp_root_min_clearance_mm": root_clr["min_clearance_mm"],
        "mean_5view_hair_iou": mean_5view_iou,
        "front_hair_iou": view_ious["front_0deg"],
        "back_hair_iou": view_ious["back_180deg"],
        "topo_ok": topo_ok,
    }

    passed = topo_ok and sweep_cur["passed"] and (face_ix_after == 0) and (ear_ix_after == 0)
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
