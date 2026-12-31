# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCraft-Harness v3 Volumetric Sculpted Hair Geometry Engine (Pure NumPy/SciPy).

Constructs watertight, closed-manifold 3D anime hair clumps from `HairCraftProgram`:
  1. Canonical Blender Z-up scalp-ellipsoid coordinate mapping.
  2. Smooth analytic C2 hair clump spine with automatic skull-clearance projection
     (guarantees 0% skull penetration by construction) + Double-Reflection Bishop RMF
     aligned outward from the skull (guarantees zero twist inversion).
  3. Five artist-grade 3D sculptural bevel cross-sections (diamond_ridge, m_ridge,
     crescent_arch, thick_prism, flat_wisp) with anime teardrop tip taper & closed caps.
  4. Optional inner sculpted base volume scalp cap preventing bald gaps.
  5. Custom normal proxy transfer (`spherical_head` / `macro_hull`) reproducing
     clean cel-shaded anime hair lighting (`@kensyouen_Y` workflow).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schema import BaseVolumeSpec, ClumpSpec, HairCraftProgram, NormalProxySpec, SkullFrame


LAYER_CLEARANCE_MM: Dict[str, float] = {
    "inner": 2.0,
    "mid": 5.5,
    "outer": 9.0,
}


# ---------------------------------------------------------------------------
# 1. Sculptural Cross-Section Bevel Profiles (u = across width, v = outward)
# ---------------------------------------------------------------------------
def get_bevel_profile_uv(profile: str) -> np.ndarray:
    """Return closed CCW 2D cross-section loop (M, 2) in normalized (width, thickness) coords.

    u in [-0.5, +0.5] spans clump width along binormal B.
    v in [-0.35, +0.65] spans thickness along outward normal N (+v faces outward).
    """
    if profile == "diamond_ridge":
        # Classic anime 6-point sculpted diamond with crisp central specular crest
        pts = [
            (0.00, 0.65),   # sharp outer highlight ridge
            (-0.32, 0.25),
            (-0.50, -0.05),
            (-0.22, -0.35),
            (0.22, -0.35),
            (0.50, -0.05),
            (0.32, 0.25),
        ]
    elif profile == "m_ridge":
        # Double-crest anime wide bang / side clump (two parallel ridges with subtle central valley)
        pts = [
            (0.00, 0.34),
            (-0.24, 0.64),
            (-0.46, 0.22),
            (-0.50, -0.10),
            (-0.24, -0.35),
            (0.24, -0.35),
            (0.50, -0.10),
            (0.46, 0.22),
            (0.24, 0.64),
        ]
    elif profile == "crescent_arch":
        # Thick curved shell hugging skull contour
        pts = [
            (0.00, 0.58),
            (-0.28, 0.44),
            (-0.50, 0.02),
            (-0.44, -0.26),
            (-0.18, -0.12),
            (0.18, -0.12),
            (0.44, -0.26),
            (0.50, 0.02),
            (0.28, 0.44),
        ]
    elif profile == "thick_prism":
        # Bold sculptural volume for back hair curtain / bob / twintails
        pts = [
            (0.00, 0.62),
            (-0.34, 0.46),
            (-0.50, 0.05),
            (-0.36, -0.38),
            (0.00, -0.46),
            (0.36, -0.38),
            (0.50, 0.05),
            (0.34, 0.46),
        ]
    else:  # "flat_wisp"
        pts = [
            (0.00, 0.52),
            (-0.50, 0.00),
            (0.00, -0.40),
            (0.50, 0.00),
        ]
    return np.asarray(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Scalp Coordinate Geometry & C2 Spine Synthesis
# ---------------------------------------------------------------------------
def scalp_point_and_normal(
    skull: SkullFrame,
    az_deg: float,
    el_deg: float,
    radial_offset_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map (azimuth_deg, elevation_deg) onto the canonical Z-up head ellipsoid."""
    c = np.asarray(skull.center_m, dtype=np.float64)
    r = np.asarray(skull.radii_m, dtype=np.float64)
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    ce, se = math.cos(el), math.sin(el)
    sa, ca = math.sin(az), math.cos(az)

    unit_dir = np.array([ce * sa, -ce * ca, se], dtype=np.float64)
    n_raw = unit_dir / np.maximum(r, 1e-6)
    n = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
    p = c + r * unit_dir + radial_offset_m * n
    return p, n


def _project_outside_skull(
    pts: np.ndarray,
    skull: SkullFrame,
    min_clearance_m: float = 0.0022,
) -> np.ndarray:
    """Smoothly project any interior spine point outside the skull ellipsoid + clearance."""
    c = np.asarray(skull.center_m, dtype=np.float64)
    r = np.asarray(skull.radii_m, dtype=np.float64) + min_clearance_m
    rel = pts - c[None, :]
    q = rel / r[None, :]
    norm_q = np.linalg.norm(q, axis=1)
    # Apply only for points in the head z-band (below jaw we allow neck/shoulder hang freely)
    in_head_band = pts[:, 2] >= (c[2] - skull.radii_m[2] * 1.12)
    need = in_head_band & (norm_q < 1.0)
    if np.any(need):
        out = pts.copy()
        scale = 1.0 / np.maximum(norm_q[need], 1e-6)
        out[need] = c[None, :] + rel[need] * scale[:, None]
        return out
    return pts


def _fit_smooth_cubic_bezier(pts: np.ndarray) -> np.ndarray:
    """Project sampled spine points onto a C2 cubic Bezier curve preserving exact root & tip."""
    k = len(pts)
    s = np.linspace(0.0, 1.0, k)
    B = np.column_stack([(1.0 - s) ** 3, 3.0 * (1.0 - s) ** 2 * s, 3.0 * (1.0 - s) * s ** 2, s ** 3])
    # Fix P0 = pts[0], P3 = pts[-1]; solve regularized least-squares for P1, P2
    p0 = pts[0]
    p3 = pts[-1]
    rhs = pts - B[:, 0:1] * p0[None, :] - B[:, 3:4] * p3[None, :]
    A = B[:, 1:3]
    # Small chord-smoothness prior prevents wild cubic loops
    p1_prior = (2.0 * p0 + p3) / 3.0
    p2_prior = (p0 + 2.0 * p3) / 3.0
    lam = 0.04
    ATA = A.T @ A + lam * np.eye(2)
    ATb = A.T @ rhs + lam * np.vstack([p1_prior, p2_prior])
    p12 = np.linalg.solve(ATA, ATb)
    return np.vstack([p0, p12[0], p12[1], p3])


def eval_cubic_bezier(ctrl: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate cubic Bezier positions and analytic unit tangents at parameters s in [0, 1]."""
    om = 1.0 - s
    B = np.column_stack([om ** 3, 3.0 * om ** 2 * s, 3.0 * om * s ** 2, s ** 3])
    dB = np.column_stack([-3.0 * om ** 2, 3.0 * om ** 2 - 6.0 * om * s, 6.0 * om * s - 3.0 * s ** 2, 3.0 * s ** 2])
    pos = B @ ctrl
    tan = dB @ ctrl
    tn = np.linalg.norm(tan, axis=1, keepdims=True)
    tan = tan / np.maximum(tn, 1e-9)
    return pos, tan


def compute_bishop_rmf(
    pts: np.ndarray,
    tangents: np.ndarray,
    skull: SkullFrame,
    tilt_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute outward-aligned Double-Reflection Bishop Rotation-Minimizing Frame (N, B)."""
    c = np.asarray(skull.center_m, dtype=np.float64)
    r = np.asarray(skull.radii_m, dtype=np.float64)
    n_pts = len(pts)

    # Initial outward normal at root from skull radial direction orthogonalized to tangent
    rel0 = (pts[0] - c) / np.maximum(r, 1e-6)
    n0 = rel0 - np.dot(rel0, tangents[0]) * tangents[0]
    if np.linalg.norm(n0) < 1e-6:
        n0 = np.array([0.0, -1.0, 0.0]) - np.dot([0.0, -1.0, 0.0], tangents[0]) * tangents[0]
    n0 = n0 / max(float(np.linalg.norm(n0)), 1e-9)

    N = np.zeros((n_pts, 3), dtype=np.float64)
    B = np.zeros((n_pts, 3), dtype=np.float64)
    N[0] = n0
    B[0] = np.cross(tangents[0], N[0])
    B[0] /= max(float(np.linalg.norm(B[0])), 1e-9)

    for i in range(n_pts - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-12:
            N[i + 1] = N[i]
        else:
            t_l = tangents[i] - (2.0 / c1) * np.dot(v1, tangents[i]) * v1
            n_l = N[i] - (2.0 / c1) * np.dot(v1, N[i]) * v1
            v2 = tangents[i + 1] - t_l
            c2 = float(np.dot(v2, v2))
            if c2 < 1e-12:
                n_next = n_l
            else:
                n_next = n_l - (2.0 / c2) * np.dot(v2, n_l) * v2
            # Gently steer normal toward outward radial so long locks never face inward
            rel_i = pts[i + 1] - c
            rel_i[2] *= 0.35  # emphasize horizontal radial outwardness below head
            rad_i = rel_i - np.dot(rel_i, tangents[i + 1]) * tangents[i + 1]
            rn = float(np.linalg.norm(rad_i))
            if rn > 1e-6:
                rad_i /= rn
                if np.dot(n_next, rad_i) < 0.0:
                    rad_i = -rad_i
                n_next = 0.85 * n_next + 0.15 * rad_i
            n_next -= np.dot(n_next, tangents[i + 1]) * tangents[i + 1]
            N[i + 1] = n_next / max(float(np.linalg.norm(n_next)), 1e-9)
        b_next = np.cross(tangents[i + 1], N[i + 1])
        B[i + 1] = b_next / max(float(np.linalg.norm(b_next)), 1e-9)

    if abs(tilt_deg) > 1e-4:
        th = math.radians(tilt_deg)
        ct, st = math.cos(th), math.sin(th)
        N_rot = ct * N + st * B
        B_rot = -st * N + ct * B
        N, B = N_rot, B_rot
    return N, B


def synthesize_clump_spine(
    clump: ClumpSpec,
    skull: SkullFrame,
    n_samples: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize smooth sculptural C2 spine + Bishop RMF + Bezier control points (4, 3).

    Returns (pts, tangents, normals, binormals, bezier_ctrl).
    """
    layer_off_m = (LAYER_CLEARANCE_MM.get(clump.layer_rank, 8.0) + clump.z_bias_mm) * 1e-3
    loft_m = clump.loft_mm * 1e-3
    flare_m = clump.flare_mm * 1e-3
    length_m = clump.length_mm * 1e-3
    wave_m = clump.wave_amp_mm * 1e-3

    # Build smooth guiding stations along s in [0, 1]
    s_guide = np.linspace(0.0, 1.0, 20)
    r_mean = float(np.mean(skull.radii_m))
    raw_pts = np.zeros((len(s_guide), 3), dtype=np.float64)

    for i, s in enumerate(s_guide):
        # Smooth azimuthal sweep + mid-section bow
        az_s = clump.root_az_deg + clump.sweep_deg * (s ** 1.15) + clump.mid_bow_deg * math.sin(math.pi * s)

        # Elevation descent: smoothly arcs over the skull dome then hangs down under gravity
        arc_angle_deg = (length_m / max(r_mean, 0.05)) * (180.0 / math.pi)
        el_crown_drop = clump.root_el_deg - arc_angle_deg * s * (0.45 + 0.55 * clump.gravity_drop)

        if clump.gravity_drop < 0.35:
            # Free-arc mode (ahoge / twin-tail bounce / floating flick)
            el_arc = clump.root_el_deg + (1.0 - clump.gravity_drop) * 28.0 * math.sin(math.pi * s) - arc_angle_deg * 0.55 * (s ** 1.4)
            el_clamped = max(-55.0, min(89.0, el_arc))
            rad_off = layer_off_m + loft_m * math.sin(math.pi * min(1.0, s * 0.92)) + flare_m * (s ** 1.5)
            p_i, n_i = scalp_point_and_normal(skull, az_s, el_clamped, rad_off)
            if abs(clump.curl_end) > 1e-4:
                p_i = p_i + (clump.curl_end * 0.025 * (s ** 3)) * n_i
            raw_pts[i] = p_i
        else:
            # Draped anime lock: arcs cleanly over skull down to equator, then hangs vertically with flare & curl
            el_on_dome = max(-18.0, el_crown_drop)
            # Excess length below the equator/nape drops along -Z
            dome_rad_len = max(0.0, math.radians(max(0.0, clump.root_el_deg - el_on_dome))) * r_mean
            hang_m = max(0.0, length_m * s - dome_rad_len)

            # Tight natural parting at root (s=0), smooth anime volume bloom around crown-to-temple
            puff_s = loft_m * (math.sin(math.pi * min(1.0, s * 1.05)) ** 1.35) * math.exp(-0.45 * s)
            rad_off = layer_off_m + puff_s + flare_m * (s ** 1.65)

            p_dome, n_dome = scalp_point_and_normal(skull, az_s, el_on_dome, rad_off)
            # Horizontal outward direction for hang flare/curl
            horiz_n = np.array([math.sin(math.radians(az_s)), -math.cos(math.radians(az_s)), 0.0], dtype=np.float64)
            horiz_t = np.array([math.cos(math.radians(az_s)), math.sin(math.radians(az_s)), 0.0], dtype=np.float64)

            p_i = p_dome.copy()
            p_i[2] -= hang_m
            # Tip curl (inward tuck < 0, outward anime flip > 0)
            curl_disp = clump.curl_end * 0.024 * (s ** 2.6)
            p_i += curl_disp * horiz_n
            # Subtle organic S-wave
            if wave_m > 1e-6:
                p_i += (wave_m * math.sin(2.0 * math.pi * clump.wave_freq * s) * (s ** 1.1)) * horiz_t
            raw_pts[i] = p_i

    # Project outside skull safely + smooth onto C2 cubic Bezier for Blender 1:1 parity
    min_clear = max(0.0022, layer_off_m * 0.45)
    safe_pts = _project_outside_skull(raw_pts, skull, min_clearance_m=min_clear)
    ctrl = _fit_smooth_cubic_bezier(safe_pts)
    # Re-project interior control points gently if Bezier chord dipped inside skull
    ctrl_check = _project_outside_skull(ctrl, skull, min_clearance_m=min_clear)
    ctrl[1:3] = ctrl_check[1:3]

    # Sample with slightly denser resolution near the pointed tip
    u = np.linspace(0.0, 1.0, n_samples)
    s_eval = 1.0 - (1.0 - u) ** 1.05
    pts, tans = eval_cubic_bezier(ctrl, s_eval)
    pts = _project_outside_skull(pts, skull, min_clearance_m=0.0020)
    # Recompute exact discrete tangents after safety projection (smooth C1/C2)
    tans_d = np.gradient(pts, axis=0)
    tans = tans_d / np.maximum(np.linalg.norm(tans_d, axis=1, keepdims=True), 1e-9)

    N, B = compute_bishop_rmf(pts, tans, skull, tilt_deg=clump.tilt_deg)
    return pts, tans, N, B, ctrl


# ---------------------------------------------------------------------------
# 3. Closed Watertight Tube Meshing & Custom Normal Proxy Transfer
# ---------------------------------------------------------------------------
def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-9)


def apply_custom_normal_proxy(
    vertices: np.ndarray,
    geom_normals: np.ndarray,
    skull: SkullFrame,
    proxy: NormalProxySpec,
    macro_center_m: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend crisp geometric normals with smooth radial proxy normals for clean anime cel shading."""
    if proxy.proxy_mode == "none" or proxy.blend_weight <= 1e-6:
        return geom_normals
    base_c = np.asarray(skull.center_m, dtype=np.float64).copy()
    if proxy.proxy_mode == "macro_hull" and macro_center_m is not None:
        base_c = 0.5 * base_c + 0.5 * macro_center_m
    base_c[2] += proxy.center_offset_z_mm * 1e-3

    # Ellipsoidal radial normal from smooth proxy
    r = np.asarray(skull.radii_m, dtype=np.float64)
    rel = (vertices - base_c[None, :]) / np.maximum(r[None, :], 1e-5)
    p_n = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)

    w = float(proxy.blend_weight)
    blended = (1.0 - w) * geom_normals + w * p_n
    return blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-9)


def build_clump_mesh(
    clump: ClumpSpec,
    skull: SkullFrame,
    n_samples: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build closed watertight manifold 3D mesh for one sculpted hair clump.

    Returns (vertices, faces, spine_pts, spine_N, spine_B, bezier_ctrl).
    """
    pts, tans, N, B, ctrl = synthesize_clump_spine(clump, skull, n_samples=n_samples)
    prof = get_bevel_profile_uv(clump.profile)
    m = len(prof)
    k = len(pts)

    # Sculptural anime hair slab plateau: expands quickly to full width, holds bold through s~0.72,
    # then tapers crisply over the final ~28% into a clean pointed anime tip (no banana gaps!).
    s = np.linspace(0.0, 1.0, k)
    root_t = max(float(clump.root_taper), 0.45)
    root_env = root_t + (1.0 - root_t) * np.sin(0.5 * math.pi * np.minimum(1.0, s / 0.18))
    tip_pow = max(2.2, 2.2 * float(clump.tip_sharpness))
    tip_env = np.maximum(clump.tip_taper, 1.0 - (s ** tip_pow))
    scale_w = root_env * tip_env
    # Thickness tapers slightly earlier near the tip for crisp anime blade edge
    scale_t = root_env * np.maximum(0.015, 1.0 - (s ** (tip_pow * 0.88)))

    w_m = clump.width_mm * 1e-3
    t_m = clump.thickness_mm * 1e-3

    # Build rings for stations 0..k-2, and a single crisp apex vertex at tip (station k-1)
    # plus a single root center cap vertex at station 0 -> guaranteed watertight closed manifold!
    n_rings = k - 1
    ring_verts = np.zeros((n_rings, m, 3), dtype=np.float64)
    for i in range(n_rings):
        off_u = (prof[:, 0] * w_m * scale_w[i])[:, None] * B[i][None, :]
        off_v = (prof[:, 1] * t_m * scale_t[i])[:, None] * N[i][None, :]
        ring_verts[i] = pts[i][None, :] + off_u + off_v

    # Ensure no cross-section vertex penetrates skull ellipsoid
    flat_rings = _project_outside_skull(ring_verts.reshape(-1, 3), skull, min_clearance_m=0.0012)
    ring_verts = flat_rings.reshape(n_rings, m, 3)

    root_cap = pts[0].copy()
    tip_apex = pts[-1].copy()
    # Make sure apex is outside skull
    tip_apex = _project_outside_skull(tip_apex[None, :], skull, min_clearance_m=0.0012)[0]

    verts = np.vstack([ring_verts.reshape(-1, 3), root_cap[None, :], tip_apex[None, :]])
    root_idx = n_rings * m
    tip_idx = n_rings * m + 1

    faces: List[Tuple[int, int, int]] = []
    # Check winding orientation from first quad so normals always point outward!
    # With CCW profile (u along B, v along N) and T = B x N (or T x N = B), verify sign directly.
    p_a = ring_verts[0, 0]
    p_b = ring_verts[0, 1]
    p_c = ring_verts[1, 0]
    test_n = np.cross(p_b - p_a, p_c - p_a)
    out_ref = 0.5 * (p_a + p_b) - pts[0]
    flip = float(np.dot(test_n, out_ref)) < 0.0

    # Side quads between consecutive rings
    for i in range(n_rings - 1):
        r0 = i * m
        r1 = (i + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            a, b, c, d = r0 + j, r0 + jn, r1 + jn, r1 + j
            if not flip:
                faces.append((a, b, c))
                faces.append((a, c, d))
            else:
                faces.append((a, c, b))
                faces.append((a, d, c))

    # Root cap fan (closes ring 0)
    for j in range(m):
        jn = (j + 1) % m
        if not flip:
            faces.append((root_idx, jn, j))
        else:
            faces.append((root_idx, j, jn))

    # Tip cone fan (closes last ring to sharp anime tip apex)
    last_r = (n_rings - 1) * m
    for j in range(m):
        jn = (j + 1) % m
        if not flip:
            faces.append((last_r + j, last_r + jn, tip_idx))
        else:
            faces.append((last_r + j, tip_idx, last_r + jn))

    faces_arr = np.asarray(faces, dtype=np.int32)
    return verts, faces_arr, pts, N, B, ctrl


def build_base_volume_mesh(
    spec: BaseVolumeSpec,
    skull: SkullFrame,
    n_az: int = 28,
    n_el: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build clean open-hem smooth scalp dome shell (inner hair backing)."""
    az_grid = np.linspace(-180.0, 180.0, n_az, endpoint=False)
    rings: List[np.ndarray] = []

    # Apex at crown top
    apex, _ = scalp_point_and_normal(skull, 0.0, 89.5, spec.crown_lift_mm * 1e-3)

    for j in range(1, n_el + 1):
        t = j / n_el  # 0 at apex -> 1 at hem
        ring = np.zeros((n_az, 3), dtype=np.float64)
        for i, az in enumerate(az_grid):
            # Smoothly interpolate hem elevation around head (front high, side mid, back low)
            ca = math.cos(math.radians(az))  # +1 front, 0 side, -1 back
            if ca >= 0.0:
                hem_el = spec.hem_el_side_deg + ca * (spec.hem_el_front_deg - spec.hem_el_side_deg)
            else:
                hem_el = spec.hem_el_side_deg + (-ca) * (spec.hem_el_back_deg - spec.hem_el_side_deg)
            el = 88.0 * (1.0 - t) + hem_el * t
            rad_m = (spec.crown_lift_mm * (1.0 - t) + spec.puff_mm * t) * 1e-3
            p, _ = scalp_point_and_normal(skull, az, el, rad_m)
            ring[i] = p
        rings.append(ring)

    verts = np.vstack([apex[None, :]] + rings)
    faces: List[Tuple[int, int, int]] = []
    # Apex fan
    for i in range(n_az):
        inxt = (i + 1) % n_az
        faces.append((0, 1 + i, 1 + inxt))
    # Bands
    for j in range(n_el - 1):
        r0 = 1 + j * n_az
        r1 = 1 + (j + 1) * n_az
        for i in range(n_az):
            inxt = (i + 1) % n_az
            faces.append((r0 + i, r1 + i, r1 + inxt))
            faces.append((r0 + i, r1 + inxt, r0 + inxt))

    faces_arr = np.asarray(faces, dtype=np.int32)
    # Orient outward relative to skull center
    c = np.asarray(skull.center_m, dtype=np.float64)
    v0, v1, v2 = verts[faces_arr[:, 0]], verts[faces_arr[:, 1]], verts[faces_arr[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    cent = (v0 + v1 + v2) / 3.0 - c[None, :]
    if float(np.mean(np.sum(fn * cent, axis=1))) < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]]
    return verts, faces_arr


# ---------------------------------------------------------------------------
# 4. Compiled Hair Model Container & OBJ Exporter
# ---------------------------------------------------------------------------
@dataclass
class CompiledClump:
    """Evaluated 3D mesh and analytic spine data for one clump (or base volume)."""

    id: str
    zone: str
    layer_rank: str
    is_base_volume: bool
    is_wisp: bool
    vertices: np.ndarray          # (V, 3) float64 meters
    faces: np.ndarray             # (F, 3) int32
    geom_normals: np.ndarray      # (V, 3) float64
    custom_normals: np.ndarray    # (V, 3) float64 (after normal proxy blend)
    spine_pts: Optional[np.ndarray] = None
    spine_N: Optional[np.ndarray] = None
    spine_B: Optional[np.ndarray] = None
    bezier_ctrl: Optional[np.ndarray] = None
    area_cm2: float = 0.0


@dataclass
class CompiledHairModel:
    """Full compiled 3D hairstyle ready for rendering, verification, or OBJ/Blender export."""

    program: HairCraftProgram
    parts: List[CompiledClump] = field(default_factory=list)

    def combined_mesh(self, include_base: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        vs, fs, ns = [], [], []
        off = 0
        for p in self.parts:
            if p.is_base_volume and not include_base:
                continue
            if len(p.vertices) == 0 or len(p.faces) == 0:
                continue
            vs.append(p.vertices)
            fs.append(p.faces + off)
            ns.append(p.custom_normals)
            off += len(p.vertices)
        if not vs:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3))
        return np.vstack(vs), np.vstack(fs), np.vstack(ns)

    def clump_parts(self) -> List[CompiledClump]:
        return [p for p in self.parts if not p.is_base_volume]


def _surface_area_cm2(v: np.ndarray, f: np.ndarray) -> float:
    if len(f) == 0:
        return 0.0
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return float(0.5 * np.sum(np.linalg.norm(cross, axis=1)) * 1e4)


def compile_program_to_mesh(program: HairCraftProgram, n_samples: int = 16) -> CompiledHairModel:
    """Compile a HairCraftProgram into closed-manifold 3D meshes + custom transferred normals."""
    parts: List[CompiledClump] = []

    # First build all geometry so macro_hull center is available if requested
    raw_items: List[Tuple[str, str, str, bool, bool, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = []

    if program.base_volume.enabled:
        bv, bf = build_base_volume_mesh(program.base_volume, program.skull)
        raw_items.append(("__BaseVolume__", "base", "inner", True, False, bv, bf, None, None, None, None))

    for clump in program.clumps:
        cv, cf, s_pts, s_N, s_B, ctrl = build_clump_mesh(clump, program.skull, n_samples=n_samples)
        raw_items.append((clump.id, clump.zone, clump.layer_rank, False, clump.is_wisp, cv, cf, s_pts, s_N, s_B, ctrl))

    all_v = [item[5] for item in raw_items if len(item[5]) > 0]
    macro_center = np.mean(np.vstack(all_v), axis=0) if all_v else np.asarray(program.skull.center_m)

    for cid, zone, layer, is_base, is_wisp, v, f, s_pts, s_N, s_B, ctrl in raw_items:
        gn = compute_vertex_normals(v, f)
        cn = apply_custom_normal_proxy(v, gn, program.skull, program.normal_proxy, macro_center_m=macro_center)
        parts.append(
            CompiledClump(
                id=cid,
                zone=zone,
                layer_rank=layer,
                is_base_volume=is_base,
                is_wisp=is_wisp,
                vertices=v,
                faces=f,
                geom_normals=gn,
                custom_normals=cn,
                spine_pts=s_pts,
                spine_N=s_N,
                spine_B=s_B,
                bezier_ctrl=ctrl,
                area_cm2=_surface_area_cm2(v, f),
            )
        )

    return CompiledHairModel(program=program, parts=parts)


def export_compiled_obj(model: CompiledHairModel, path: Path) -> Path:
    """Export compiled hair model as grouped Wavefront OBJ with custom normals (`vn`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        f"# HairCraft-Harness v3 Export ({model.program.character_id}, stage={model.program.stage})",
        f"# Clumps: {len(model.clump_parts())}, NormalProxy: {model.program.normal_proxy.proxy_mode}",
    ]
    v_off = 1
    for part in model.parts:
        lines.append(f"o {part.id}")
        lines.append(f"g {part.zone}")
        for vx, vy, vz in part.vertices:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for nx, ny, nz in part.custom_normals:
            lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
        for a, b, c in part.faces:
            ia, ib, ic = int(a) + v_off, int(b) + v_off, int(c) + v_off
            lines.append(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}")
        v_off += len(part.vertices)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
