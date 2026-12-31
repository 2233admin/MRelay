"""Core pure-NumPy/SciPy 3D geometry, rasterizer, exact check primitives, and OBJ I/O.

Clean-room GPL-3.0-or-later implementation (zero bpy runtime, zero closed APIs).
Implements key geometric verification primitives inspired by:
  - toyxyz/Anime-Character-AI-Guide (MIT code / CC BY 4.0 QA-6, OUT-2 312-dir sweep, HAIR-3 flat-ID sweep)
  - @kensyouen_Y NPR outer normal-proxy transfer verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class MeshPart:
    name: str
    layer: str  # "L0", "L1", "L2", "L3", "L4_hair", "L4_acc"
    part_id: int  # Flat-ID integer for unfiltered QA sweeps
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int32
    normals: Optional[np.ndarray] = None  # (V, 3) float64 (custom/proxy normals allowed)
    region_ids: Optional[np.ndarray] = None  # (F,) int32 per-face semantic sub-region ID
    color_rgb: Tuple[int, int, int] = (200, 200, 200)
    visible: bool = True
    metadata: Dict[str, object] = field(default_factory=dict)

    def copy(self) -> "MeshPart":
        return MeshPart(
            name=self.name,
            layer=self.layer,
            part_id=self.part_id,
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            normals=None if self.normals is None else self.normals.copy(),
            region_ids=None if self.region_ids is None else self.region_ids.copy(),
            color_rgb=self.color_rgb,
            visible=self.visible,
            metadata=dict(self.metadata),
        )


def compute_face_normals(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit face normals (F, 3) and triangle areas (F,)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-12, norms, 1.0)
    unit_n = cross / safe[:, None]
    return unit_n, areas


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals (V, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], cross)
    np.add.at(vn, faces[:, 1], cross)
    np.add.at(vn, faces[:, 2], cross)
    lens = np.linalg.norm(vn, axis=1)
    safe = np.where(lens > 1e-12, lens, 1.0)
    vn = vn / safe[:, None]
    return vn


def quads_to_tris(quads: np.ndarray) -> np.ndarray:
    """Convert (Q, 4) quad indices to (2Q, 3) triangles preserving CCW winding."""
    q = np.asarray(quads, dtype=np.int32)
    t1 = q[:, [0, 1, 2]]
    t2 = q[:, [0, 2, 3]]
    return np.vstack([t1, t2])


def check_mesh_topology_and_winding(
    verts: np.ndarray,
    faces: np.ndarray,
    ref_center: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Deterministic topology, degeneracy, manifoldness, and winding check."""
    finite_ok = bool(np.all(np.isfinite(verts)))
    fn, areas = compute_face_normals(verts, faces)
    n_degenerate = int(np.sum(areas < 1e-9))

    # Directed edge count for manifoldness and consistent orientation check
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    dir_edges = np.vstack([e01, e12, e20])
    undir_edges = np.sort(dir_edges, axis=1)
    # Count occurrences of each undirected edge
    _, u_counts = np.unique(undir_edges, axis=0, return_counts=True)
    n_non_manifold_edges = int(np.sum(u_counts > 2))
    n_boundary_edges = int(np.sum(u_counts == 1))

    # Winding consistency: check duplicate directed edges (means adjacent faces have opposite winding)
    _, d_counts = np.unique(dir_edges, axis=0, return_counts=True)
    n_winding_conflicts = int(np.sum(d_counts > 1))

    # Optional outward check relative to centroid for closed/star-shaped shells
    inward_frac = 0.0
    if ref_center is not None:
        centroids = verts[faces].mean(axis=1)
        dots = np.sum((centroids - ref_center[None, :]) * fn, axis=1)
        inward_frac = float(np.mean(dots < 0.0))

    return {
        "finite_ok": finite_ok,
        "n_vertices": int(len(verts)),
        "n_faces": int(len(faces)),
        "n_degenerate": n_degenerate,
        "min_area_mm2": float(areas.min() * 1e6) if len(areas) else 0.0,
        "n_non_manifold_edges": n_non_manifold_edges,
        "n_boundary_edges": n_boundary_edges,
        "n_winding_conflicts": n_winding_conflicts,
        "inward_frac": inward_frac,
        "passed": finite_ok and n_degenerate == 0 and n_non_manifold_edges == 0 and n_winding_conflicts == 0,
    }


def extract_boundary_loops(faces: np.ndarray) -> List[List[int]]:
    """Extract ordered boundary vertex loops (edges with multiplicity 1)."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    dir_edges = np.vstack([e01, e12, e20])
    undir = np.sort(dir_edges, axis=1)
    # Use structured encoding for fast counting
    n_max = int(faces.max()) + 1 if len(faces) else 1
    keys = undir[:, 0].astype(np.int64) * n_max + undir[:, 1].astype(np.int64)
    uniq, idx, counts = np.unique(keys, return_index=True, return_counts=True)
    b_edges = dir_edges[idx[counts == 1]]

    nxt: Dict[int, List[int]] = {}
    for u, v in b_edges:
        nxt.setdefault(int(u), []).append(int(v))

    visited_edges = set()
    loops: List[List[int]] = []
    for u, v in b_edges:
        e = (int(u), int(v))
        if e in visited_edges:
            continue
        loop = [int(u)]
        cur_u, cur_v = int(u), int(v)
        while True:
            visited_edges.add((cur_u, cur_v))
            loop.append(cur_v)
            if cur_v == loop[0]:
                break
            cands = [w for w in nxt.get(cur_v, []) if (cur_v, w) not in visited_edges]
            if not cands:
                break
            cur_u, cur_v = cur_v, cands[0]
        loops.append(loop)
    return loops


def check_local_signed_clearance(
    query_pts: np.ndarray,
    support_verts: np.ndarray,
    support_normals: np.ndarray,
    restrict_vertex_mask: Optional[np.ndarray] = None,
    min_clearance_mm: float = 1.5,
) -> Dict[str, object]:
    """Local directed projection dot(p - q, n) on restricted support patch (replaces broken global GWN)."""
    if restrict_vertex_mask is not None:
        sv = support_verts[restrict_vertex_mask]
        sn = support_normals[restrict_vertex_mask]
    else:
        sv = support_verts
        sn = support_normals

    if len(sv) == 0 or len(query_pts) == 0:
        return {
            "n_query": int(len(query_pts)),
            "min_clearance_mm": 0.0,
            "p05_clearance_mm": 0.0,
            "n_penetrating": 0,
            "n_below_threshold": 0,
            "violating_indices": [],
            "passed": True,
        }

    tree = cKDTree(sv)
    _, nn_idx = tree.query(query_pts, k=1)
    q = sv[nn_idx]
    n = sn[nn_idx]
    signed_m = np.sum((query_pts - q) * n, axis=1)
    signed_mm = signed_m * 1000.0
    viol = np.where(signed_mm < min_clearance_mm)[0]
    pen = np.where(signed_mm < 0.0)[0]
    return {
        "n_query": int(len(query_pts)),
        "min_clearance_mm": float(np.min(signed_mm)),
        "p05_clearance_mm": float(np.percentile(signed_mm, 5)),
        "median_clearance_mm": float(np.median(signed_mm)),
        "n_penetrating": int(len(pen)),
        "n_below_threshold": int(len(viol)),
        "violating_indices": viol.tolist(),
        "nearest_support_pts": q,
        "nearest_support_normals": n,
        "signed_mm": signed_mm,
        "passed": int(len(pen)) == 0 and int(len(viol)) == 0,
    }


def _segment_tri_intersect_batch(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """Vectorized Möller-Trumbore segment-triangle intersection for aligned (M, 3) arrays."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.sum(e1 * h, axis=1)
    parallel = np.abs(a) < eps
    f = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, a))
    s = p0 - v0
    u = f * np.sum(s * h, axis=1)
    q = np.cross(s, e1)
    v = f * np.sum(d * q, axis=1)
    t = f * np.sum(e2 * q, axis=1)
    hit = (~parallel) & (u > eps) & (u < 1.0 - eps) & (v > eps) & (u + v < 1.0 - eps) & (t > eps) & (t < 1.0 - eps)
    return hit


def check_triangle_pair_intersections(
    verts_a: np.ndarray,
    faces_a: np.ndarray,
    verts_b: np.ndarray,
    faces_b: np.ndarray,
    margin_m: float = 1e-4,
) -> Dict[str, object]:
    """AABB-culled exact triangle-triangle crossing check between two disjoint layers."""
    if len(faces_a) == 0 or len(faces_b) == 0:
        return {"n_aabb_pairs": 0, "n_intersecting_pairs": 0, "intersecting_faces_a": [], "passed": True}

    ta = verts_a[faces_a]  # (Fa, 3, 3)
    tb = verts_b[faces_b]  # (Fb, 3, 3)
    a_min = ta.min(axis=1) - margin_m
    a_max = ta.max(axis=1) + margin_m
    b_min = tb.min(axis=1) - margin_m
    b_max = tb.max(axis=1) + margin_m

    # Fast spatial cull via triangle centroids + max radius
    ca = ta.mean(axis=1)
    cb = tb.mean(axis=1)
    ra = np.max(np.linalg.norm(ta - ca[:, None, :], axis=2), axis=1)
    rb = np.max(np.linalg.norm(tb - cb[:, None, :], axis=2), axis=1)
    max_r = float(ra.max() + rb.max() + margin_m)

    tree_b = cKDTree(cb)
    cand_lists = tree_b.query_ball_point(ca, r=max_r)

    pair_a: List[int] = []
    pair_b: List[int] = []
    for ia, blist in enumerate(cand_lists):
        if not blist:
            continue
        b_idx = np.asarray(blist, dtype=np.int32)
        overlap = np.all((a_min[ia] <= b_max[b_idx]) & (a_max[ia] >= b_min[b_idx]), axis=1)
        hit_b = b_idx[overlap]
        if len(hit_b):
            pair_a.extend([ia] * len(hit_b))
            pair_b.extend(hit_b.tolist())

    if not pair_a:
        return {"n_aabb_pairs": 0, "n_intersecting_pairs": 0, "intersecting_faces_a": [], "passed": True}

    pa = np.asarray(pair_a, dtype=np.int32)
    pb = np.asarray(pair_b, dtype=np.int32)

    # Test 3 edges of A against triangle B, and 3 edges of B against triangle A
    A0, A1, A2 = ta[pa, 0], ta[pa, 1], ta[pa, 2]
    B0, B1, B2 = tb[pb, 0], tb[pb, 1], tb[pb, 2]

    hit = (
        _segment_tri_intersect_batch(A0, A1, B0, B1, B2)
        | _segment_tri_intersect_batch(A1, A2, B0, B1, B2)
        | _segment_tri_intersect_batch(A2, A0, B0, B1, B2)
        | _segment_tri_intersect_batch(B0, B1, A0, A1, A2)
        | _segment_tri_intersect_batch(B1, B2, A0, A1, A2)
        | _segment_tri_intersect_batch(B2, B0, A0, A1, A2)
    )
    hit_idx = np.where(hit)[0]
    bad_a = sorted(set(pa[hit_idx].tolist()))
    return {
        "n_aabb_pairs": int(len(pa)),
        "n_intersecting_pairs": int(len(hit_idx)),
        "intersecting_faces_a": bad_a,
        "passed": int(len(hit_idx)) == 0,
    }


def build_camera_from_angles(
    center_xyz: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    world_height_m: float,
    width_px: int,
    height_px: int,
) -> Dict[str, object]:
    """Build orthographic camera dictionary matching MRelay/VRM Z-up, -Y-front convention."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    # At az=0, el=0: camera sits at -Y looking toward +Y (forward=[0,1,0], right=[1,0,0], up=[0,0,1])
    # Eye direction from center toward camera:
    eye_dir = np.array([
        -math.sin(az) * math.cos(el),
        -math.cos(az) * math.cos(el),
        math.sin(el),
    ], dtype=np.float64)
    fwd = -eye_dir
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(fwd, world_up)) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return {
        "view_name": f"az{azimuth_deg:.0f}_el{elevation_deg:.0f}",
        "center_xyz_m": center_xyz.tolist(),
        "width_px": int(width_px),
        "height_px": int(height_px),
        "world_height_m": float(world_height_m),
        "px_per_m": float(height_px / world_height_m),
        "right_vec": right.tolist(),
        "up_vec": up.tolist(),
        "forward_vec": fwd.tolist(),
    }


def project_points_ortho(points: np.ndarray, camera: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points into pixel (u, v) and depth along forward_vec."""
    c = np.asarray(camera["center_xyz_m"], dtype=np.float64)
    r = np.asarray(camera["right_vec"], dtype=np.float64)
    u_vec = np.asarray(camera["up_vec"], dtype=np.float64)
    f_vec = np.asarray(camera["forward_vec"], dtype=np.float64)
    ppm = float(camera["px_per_m"])
    W = int(camera["width_px"])
    H = int(camera["height_px"])

    rel = points - c[None, :]
    x = rel @ r
    y = rel @ u_vec
    z = rel @ f_vec  # smaller z is closer to camera

    px = W * 0.5 + x * ppm
    py = H * 0.5 - y * ppm
    return px, py, z


def rasterize_parts(
    parts: Sequence[MeshPart],
    camera: Dict[str, object],
    render_rgb: bool = False,
    light_dir: Optional[np.ndarray] = None,
    use_region_ids: bool = False,
    scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Fast rasterizer: C++ cv2 silhouette/depth-sorted RGB for speed, exact Z-buffer for unfiltered ID checks."""
    import cv2

    W = max(16, int(round(int(camera["width_px"]) * scale)))
    H = max(16, int(round(int(camera["height_px"]) * scale)))
    cam = dict(camera)
    cam["width_px"] = W
    cam["height_px"] = H
    cam["px_per_m"] = float(camera["px_per_m"]) * scale

    fwd = np.asarray(cam["forward_vec"], dtype=np.float64)

    # FAST PATH 1: Pure binary silhouette (used heavily inside Search Loops -> <1 ms via C++ OpenCV!)
    if (not render_rgb) and (not use_region_ids):
        id_map = np.zeros((H, W), dtype=np.int32)
        for part in parts:
            if not part.visible or len(part.faces) == 0:
                continue
            F_arr = np.asarray(part.faces, dtype=np.int32)
            if F_arr.ndim != 2 or F_arr.shape[1] != 3 or len(F_arr) == 0:
                continue
            px, py, _ = project_points_ortho(part.vertices, cam)
            pts = np.stack([px[F_arr], py[F_arr]], axis=2)  # (F, 3, 2)
            valid = np.all(np.isfinite(pts), axis=(1, 2))
            if not np.any(valid):
                continue
            pts_v = np.clip(pts[valid], -30000.0, 30000.0)
            polys = np.ascontiguousarray(np.round(pts_v), dtype=np.int32)
            mask_u8 = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(mask_u8, polys, 1)
            id_map[mask_u8 > 0] = part.part_id
        return {"id_map": id_map}

    # FAST PATH 2: Depth-sorted C++ OpenCV painter's rasterizer (NPR RGB + flat unfiltered Region IDs)
    if light_dir is None:
        ld = np.array([0.35, -0.75, 0.55], dtype=np.float64)
    else:
        ld = np.asarray(light_dir, dtype=np.float64)
    ld = ld / max(np.linalg.norm(ld), 1e-12)

    all_polys = []
    all_z = []
    all_ids = []
    all_cols = []
    all_facing = []

    for part in parts:
        if not part.visible or len(part.faces) == 0:
            continue
        V = part.vertices
        F = np.asarray(part.faces, dtype=np.int32)
        if F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
            continue
        px, py, pz = project_points_ortho(V, cam)
        fn, _ = compute_face_normals(V, F)
        face_dot_cam = -(fn @ fwd)
        f_facing = np.where(face_dot_cam >= 0.0, 1, -1).astype(np.int8)

        # Keep all triangles and rely on strict far-to-near depth sorting (avoids silhouette notches on curved tubes)
        keep = np.ones(len(F), dtype=bool)
        idx = np.where(keep)[0]
        if len(idx) == 0:
            continue

        F_k = F[idx]
        pts_k = np.stack([px[F_k], py[F_k]], axis=2)
        valid_k = np.all(np.isfinite(pts_k), axis=(1, 2)) & np.all(np.isfinite(pz[F_k]), axis=1)
        if not np.any(valid_k):
            continue
        idx = idx[valid_k]
        F_k = F[idx]
        pts_k = np.clip(pts_k[valid_k], -30000.0, 30000.0)
        polys = np.ascontiguousarray(np.round(pts_k), dtype=np.int32)
        z_mean = pz[F_k].mean(axis=1)
        f_ids = part.region_ids[idx] if (use_region_ids and part.region_ids is not None) else np.full(len(idx), part.part_id, dtype=np.int32)

        all_polys.append(polys)
        all_z.append(z_mean)
        all_ids.append(f_ids)
        all_facing.append(f_facing[idx])

        if render_rgb:
            vn = part.normals if part.normals is not None else compute_vertex_normals(V, F)
            f_vn = vn[F_k].mean(axis=1)
            f_vn /= np.maximum(np.linalg.norm(f_vn, axis=1, keepdims=True), 1e-8)
            ndotl = f_vn @ ld
            # 3-band anime cel ramp
            shade = np.where(ndotl > 0.32, 1.0, np.where(ndotl > -0.12, 0.80, 0.58))
            base_col = np.array(part.color_rgb, dtype=np.float64)
            cols = np.clip(shade[:, None] * base_col[None, :], 0, 255).astype(np.uint8)
            all_cols.append(cols)

    id_map = np.zeros((H, W), dtype=np.int32)
    facing_map = np.zeros((H, W), dtype=np.int8)
    rgb_map = np.full((H, W, 3), 245, dtype=np.uint8) if render_rgb else None

    z_buf = None
    if all_polys:
        P_cat = np.concatenate(all_polys, axis=0)
        Z_cat = np.concatenate(all_z, axis=0)
        ID_cat = np.concatenate(all_ids, axis=0)
        FA_cat = np.concatenate(all_facing, axis=0)
        if use_region_ids and (not render_rgb):
            # Exact per-pixel barycentric Z-buffer for unfiltered Flat-ID QA checks (e.g. HAIR-3 96x96 sweeps)
            z_buf = np.full((H, W), np.inf, dtype=np.float64)
            # Re-project floating-point (px, py, pz) per triangle for exact depth interpolation
            for part in parts:
                if not part.visible or len(part.faces) == 0:
                    continue
                V = part.vertices
                F = np.asarray(part.faces, dtype=np.int32)
                px, py, pz = project_points_ortho(V, cam)
                fn, _ = compute_face_normals(V, F)
                f_facing = np.where(-(fn @ fwd) >= 0.0, 1, -1).astype(np.int8)
                f_ids = part.region_ids if part.region_ids is not None else np.full(len(F), part.part_id, dtype=np.int32)

                x0, x1, x2 = px[F[:, 0]], px[F[:, 1]], px[F[:, 2]]
                y0, y1, y2 = py[F[:, 0]], py[F[:, 1]], py[F[:, 2]]
                z0, z1, z2 = pz[F[:, 0]], pz[F[:, 1]], pz[F[:, 2]]
                area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                valid = np.isfinite(area) & (np.abs(area) > 1e-6)
                for fi in np.where(valid)[0]:
                    min_x = max(0, int(math.floor(min(x0[fi], x1[fi], x2[fi]))))
                    max_x = min(W - 1, int(math.ceil(max(x0[fi], x1[fi], x2[fi]))))
                    min_y = max(0, int(math.floor(min(y0[fi], y1[fi], y2[fi]))))
                    max_y = min(H - 1, int(math.ceil(max(y0[fi], y1[fi], y2[fi]))))
                    if min_x > max_x or min_y > max_y:
                        continue
                    xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
                    ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5
                    inv_a = 1.0 / area[fi]
                    w0 = ((x1[fi] - xs) * (y2[fi] - ys) - (x2[fi] - xs) * (y1[fi] - ys)) * inv_a
                    w1 = ((x2[fi] - xs) * (y0[fi] - ys) - (x0[fi] - xs) * (y2[fi] - ys)) * inv_a
                    w2 = 1.0 - w0 - w1
                    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                    if not np.any(inside):
                        continue
                    z_tri = w0 * z0[fi] + w1 * z1[fi] + w2 * z2[fi]
                    sub_z = z_buf[min_y : max_y + 1, min_x : max_x + 1]
                    closer = inside & (z_tri < sub_z)
                    if np.any(closer):
                        sub_z[closer] = z_tri[closer]
                        id_map[min_y : max_y + 1, min_x : max_x + 1][closer] = int(f_ids[fi])
                        facing_map[min_y : max_y + 1, min_x : max_x + 1][closer] = int(f_facing[fi])
        else:
            order = np.argsort(-Z_cat)  # far to near (smaller z is closer)
            if render_rgb:
                C_cat = np.concatenate(all_cols, axis=0)
                for k in order:
                    tri = P_cat[k]
                    c = (int(C_cat[k, 0]), int(C_cat[k, 1]), int(C_cat[k, 2]))
                    cv2.fillConvexPoly(rgb_map, tri, c)
                    cv2.fillConvexPoly(id_map, tri, int(ID_cat[k]))
            else:
                for k in order:
                    tri = P_cat[k]
                    cv2.fillConvexPoly(id_map, tri, int(ID_cat[k]))
                    cv2.fillConvexPoly(facing_map, tri, int(FA_cat[k]))

    out = {"id_map": id_map, "facing": facing_map}
    if z_buf is not None:
        out["z_buf"] = z_buf
    if rgb_map is not None:
        out["rgb"] = rgb_map
    return out


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    inter = int(np.sum(p & g))
    union = int(np.sum(p | g))
    if union == 0:
        return 1.0
    return float(inter / union)


def generate_312_directions() -> np.ndarray:
    """OUT-2 exact 312 spherical directions: 24 azimuths (15 deg) x 13 elevations (-88, -75..+75, +88)."""
    az_deg = np.arange(0.0, 360.0, 15.0)
    el_deg = np.array([-88.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 88.0])
    dirs = []
    for el in el_deg:
        er = math.radians(el)
        ce, se = math.cos(er), math.sin(er)
        for az in az_deg:
            ar = math.radians(az)
            dirs.append([math.cos(ar) * ce, math.sin(ar) * ce, se])
    return np.asarray(dirs, dtype=np.float64)


def run_312_dir_visibility_sweep(
    boundary_pts: np.ndarray,
    boundary_normals: np.ndarray,
    occluder_verts: np.ndarray,
    occluder_faces: np.ndarray,
    ray_offset_m: float = 0.002,
    max_sample_pts: int = 84,
) -> Dict[str, object]:
    """Batch-vectorized OUT-2 312-direction ray visibility sweep (exact Möller-Trumbore)."""
    dirs = generate_312_directions()  # (312, 3)
    if len(boundary_pts) == 0 or len(occluder_faces) == 0:
        return {
            "n_directions": len(dirs),
            "n_samples": int(len(boundary_pts)),
            "n_tested_rays": 0,
            "n_leaked_samples": 0,
            "n_leaked_rays": 0,
            "leaked_sample_indices": [],
            "passed": True,
        }

    if len(boundary_pts) > max_sample_pts:
        idx = np.linspace(0, len(boundary_pts) - 1, max_sample_pts).astype(np.int32)
        pts = boundary_pts[idx]
        nrms = boundary_normals[idx]
        orig_idx = idx
    else:
        pts = boundary_pts
        nrms = boundary_normals
        orig_idx = np.arange(len(boundary_pts), dtype=np.int32)

    T = occluder_verts[occluder_faces]  # (F, 3, 3)
    V0 = T[:, 0, :]
    E1 = T[:, 1, :] - V0
    E2 = T[:, 2, :] - V0

    leaked_samples = []
    total_leaked_rays = 0
    total_tested_rays = 0

    for si in range(len(pts)):
        p = pts[si] + ray_offset_m * nrms[si]
        out_mask = (dirs @ nrms[si]) > 0.15
        D = dirs[out_mask]  # (R, 3)
        R = len(D)
        if R == 0:
            continue
        total_tested_rays += R

        # Precompute S = p - V0 (F, 3) and Q = cross(S, E1) (F, 3) ONCE per sample point!
        S = p[None, :] - V0  # (F, 3)
        Q = np.cross(S, E1)  # (F, 3)
        e2_dot_q = np.sum(E2 * Q, axis=1)  # (F,)

        # Vectorized (R, F) Möller-Trumbore:
        # H[r, f] = cross(D[r], E2[f]); a[r, f] = E1[f] . H[r, f] = D[r] . cross(E2[f], E1[f]) = -D[r] . N_tri[f]
        N_tri = np.cross(E1, E2)  # (F, 3)
        A = -(D @ N_tri.T)  # (R, F)
        valid_a = np.abs(A) > 1e-8
        inv_a = np.where(valid_a, 1.0 / np.where(valid_a, A, 1.0), 0.0)

        # u = (S . cross(D, E2)) / a = (D . cross(E2, S)) / a
        E2_x_S = np.cross(E2, S)  # (F, 3)
        U = (D @ E2_x_S.T) * inv_a  # (R, F)

        # v = (D . Q) / a
        V_bary = (D @ Q.T) * inv_a  # (R, F)

        # t = (E2 . Q) / a
        T_dist = e2_dot_q[None, :] * inv_a  # (R, F)

        hits = valid_a & (U >= -1e-5) & (V_bary >= -1e-5) & (U + V_bary <= 1.0 + 1e-5) & (T_dist > 1e-4)
        ray_occluded = np.any(hits, axis=1)  # (R,)
        n_leak = int(np.sum(~ray_occluded))
        if n_leak > 0:
            leaked_samples.append(int(orig_idx[si]))
            total_leaked_rays += n_leak

    return {
        "n_directions": len(dirs),
        "n_samples": int(len(pts)),
        "n_tested_rays": int(total_tested_rays),
        "n_leaked_samples": int(len(leaked_samples)),
        "n_leaked_rays": int(total_leaked_rays),
        "leaked_sample_indices": leaked_samples,
        "passed": int(len(leaked_samples)) == 0,
    }


def export_and_reopen_obj_verify(parts: Sequence[MeshPart], out_obj_path: Path) -> Dict[str, object]:
    """Export layered multi-group OBJ with custom vertex normals and re-parse from disk (QA-6)."""
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# MRelay Unit-Isolated Layered Character Export (GPL-3.0-or-later, zero bpy)"]
    v_offset = 1
    expected_v = 0
    expected_f = 0
    expected_groups = []

    for part in parts:
        if len(part.faces) == 0:
            continue
        vn = part.normals if part.normals is not None else compute_vertex_normals(part.vertices, part.faces)
        gname = f"{part.layer}__{part.name}"
        expected_groups.append(gname)
        lines.append(f"o {gname}")
        lines.append(f"g {gname}")
        for vx, vy, vz in part.vertices:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for nx, ny, nz in vn:
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
        for i0, i1, i2 in part.faces:
            a, b, c = int(i0) + v_offset, int(i1) + v_offset, int(i2) + v_offset
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        v_offset += len(part.vertices)
        expected_v += len(part.vertices)
        expected_f += len(part.faces)

    out_obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Independent reopen & parse
    re_v, re_vn, re_f = 0, 0, 0
    re_groups = []
    for line in out_obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            re_v += 1
        elif line.startswith("vn "):
            re_vn += 1
        elif line.startswith("f "):
            re_f += 1
        elif line.startswith("g "):
            re_groups.append(line.split()[1])

    passed = (re_v == expected_v) and (re_vn == expected_v) and (re_f == expected_f) and (re_groups == expected_groups)
    return {
        "obj_path": str(out_obj_path),
        "file_bytes": int(out_obj_path.stat().st_size),
        "expected_vertices": expected_v,
        "reopened_vertices": re_v,
        "reopened_normals": re_vn,
        "expected_faces": expected_f,
        "reopened_faces": re_f,
        "groups_match": re_groups == expected_groups,
        "n_groups": len(re_groups),
        "passed": passed,
    }
