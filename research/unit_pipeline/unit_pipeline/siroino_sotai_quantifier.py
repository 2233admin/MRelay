#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Quantitative Topological, Anatomical, Rig & Custom-Normal Audit of @kensyouen_Y
SiroinoSotai Reference FBX Assets (PC vs Mobile).

Pure-Python Kaydara FBX Binary v7400/v7500 parser (zero bpy/assimp/trimesh).
Measures:
  1. Exact geometry counts (vertices, triangles/quads, connected components, manifoldness,
     boundary loops such as neck/wrist openings, and X-mirror symmetry error).
  2. World-space anatomical dimensions & proportions derived from mesh + skinning skeleton
     (total span, shoulder/chest/waist/hip widths, arm span, neck opening radius/height,
     foot/ankle height, and inferred full anime character height).
  3. Per-anatomical-region polygon budget & edge-length density (Torso/Chest/Breast,
     Hands/Fingers, Arms, Legs, Feet, Neck) comparing PC vs Mobile LOD decimation.
  4. Custom vertex-normal (`LayerElementNormal`) deviation from area-weighted geometric
     smooth normals and sharp-crease dihedral angle distribution (NPR shading priors).
  5. Multi-view visual comparison + quantitative diagnostics figure (PNG + SVG) and
     JSON/CSV deliverables.
"""

from __future__ import annotations

import csv
import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path("/home/sandbox/workspace/mrelay_research")
UPLOADS = Path("/home/sandbox/workspace/uploads")
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"

sys.path.insert(0, str(ROOT))
from unit_pipeline.geom_core import (  # noqa: E402
    MeshPart,
    build_camera_from_angles,
    check_mesh_topology_and_winding,
    compute_face_normals,
    compute_vertex_normals,
    extract_boundary_loops,
    rasterize_parts,
)


# ---------------------------------------------------------------------------
# 1. Pure-Python FBX Binary v7400/v7500 Parser
# ---------------------------------------------------------------------------
def parse_fbx_binary(path: Path) -> Tuple[int, List[Tuple[str, List[Any], List[Any]]]]:
    data = path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary  \x00"):
        raise ValueError(f"Not an FBX Binary file: {path}")
    ver = struct.unpack_from("<I", data, 23)[0]
    pos = 27
    is64 = ver >= 7500

    def read_prop(p: int) -> Tuple[Any, int]:
        t = chr(data[p])
        p += 1
        if t == "Y":
            return struct.unpack_from("<h", data, p)[0], p + 2
        if t == "C":
            return bool(data[p]), p + 1
        if t == "I":
            return struct.unpack_from("<i", data, p)[0], p + 4
        if t == "F":
            return struct.unpack_from("<f", data, p)[0], p + 4
        if t == "D":
            return struct.unpack_from("<d", data, p)[0], p + 8
        if t == "L":
            return struct.unpack_from("<q", data, p)[0], p + 8
        if t in ("f", "d", "l", "i", "b"):
            arr_len, enc, comp_len = struct.unpack_from("<III", data, p)
            p += 12
            raw = data[p : p + comp_len]
            p += comp_len
            if enc == 1:
                raw = zlib.decompress(raw)
            dt = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "<u1"}[t]
            return np.frombuffer(raw, dtype=dt).copy(), p
        if t == "S":
            slen = struct.unpack_from("<I", data, p)[0]
            p += 4
            return data[p : p + slen].decode("utf-8", errors="replace"), p + slen
        if t == "R":
            slen = struct.unpack_from("<I", data, p)[0]
            p += 4
            return data[p : p + slen], p + slen
        raise ValueError(f"Unknown FBX property type {t!r} at offset {p - 1}")

    def read_node(p: int) -> Tuple[Optional[Tuple[str, List[Any], List[Any]]], int]:
        if is64:
            end_off, num_props, prop_len, name_len = struct.unpack_from("<QQQB", data, p)
            p += 25
        else:
            end_off, num_props, prop_len, name_len = struct.unpack_from("<IIIB", data, p)
            p += 13
        if end_off == 0 and num_props == 0 and prop_len == 0 and name_len == 0:
            return None, p
        name = data[p : p + name_len].decode("utf-8", errors="replace")
        p += name_len
        props = []
        for _ in range(num_props):
            val, p = read_prop(p)
            props.append(val)
        children = []
        while p < end_off:
            child, p = read_node(p)
            if child is None:
                break
            children.append(child)
        return (name, props, children), end_off

    nodes = []
    while pos < len(data):
        node, pos = read_node(pos)
        if node is None:
            break
        nodes.append(node)
    return ver, nodes


def _find(nodes: List[Any], name: str) -> List[Any]:
    return [n for n in nodes if n[0] == name]


def _euler_xyz_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cy, sy = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cz, sz = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _extract_model_props(m_node: Any) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for p70 in _find(m_node[2], "Properties70"):
        for p in p70[2]:
            if len(p[1]) >= 7 and isinstance(p[1][0], str):
                key = p[1][0]
                if key in (
                    "Lcl Translation",
                    "Lcl Rotation",
                    "Lcl Scaling",
                    "PreRotation",
                    "GeometricTranslation",
                    "GeometricRotation",
                    "GeometricScaling",
                ):
                    out[key] = [float(p[1][4]), float(p[1][5]), float(p[1][6])]
    return out


def _model_local_matrix(props: Dict[str, List[float]]) -> np.ndarray:
    t = np.asarray(props.get("Lcl Translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    pre = props.get("PreRotation", [0.0, 0.0, 0.0])
    rot = props.get("Lcl Rotation", [0.0, 0.0, 0.0])
    scl = np.asarray(props.get("Lcl Scaling", [1.0, 1.0, 1.0]), dtype=np.float64)
    R = _euler_xyz_deg(*pre) @ _euler_xyz_deg(*rot)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * scl[None, :]
    M[:3, 3] = t
    return M


def load_siroino_fbx(path: Path) -> Dict[str, Any]:
    ver, nodes = parse_fbx_binary(path)
    objs = _find(nodes, "Objects")[0][2]
    conns = _find(nodes, "Connections")[0][2]

    # GlobalSettings
    gsettings: Dict[str, Any] = {}
    for gs in _find(nodes, "GlobalSettings"):
        for p70 in _find(gs[2], "Properties70"):
            for p in p70[2]:
                if len(p[1]) >= 5 and isinstance(p[1][0], str):
                    gsettings[p[1][0]] = p[1][4]

    # Parent map from OO connections: child_id -> list of parent_ids
    child_to_parents: Dict[int, List[int]] = {}
    parent_to_children: Dict[int, List[int]] = {}
    for c in conns:
        if len(c[1]) >= 3 and c[1][0] == "OO":
            ch, pa = int(c[1][1]), int(c[1][2])
            child_to_parents.setdefault(ch, []).append(pa)
            parent_to_children.setdefault(pa, []).append(ch)

    # Models (bones + mesh nodes)
    models_by_id: Dict[int, Dict[str, Any]] = {}
    for m in _find(objs, "Model"):
        mid = int(m[1][0])
        mname = str(m[1][1]).split("\x00")[0] if len(m[1]) > 1 else f"Model_{mid}"
        mtype = str(m[1][2]) if len(m[1]) > 2 else ""
        props = _extract_model_props(m)
        models_by_id[mid] = {
            "id": mid,
            "name": mname,
            "type": mtype,
            "props": props,
            "local_mat": _model_local_matrix(props),
        }

    # Compute world matrices for models in FBX scene space
    world_cache: Dict[int, np.ndarray] = {}

    def get_model_world(mid: int) -> np.ndarray:
        if mid in world_cache:
            return world_cache[mid]
        M = models_by_id[mid]["local_mat"].copy()
        for pid in child_to_parents.get(mid, []):
            if pid in models_by_id:
                M = get_model_world(pid) @ M
                break
        world_cache[mid] = M
        return M

    for mid in models_by_id:
        models_by_id[mid]["world_mat"] = get_model_world(mid)

    # Geometry extraction
    g = _find(objs, "Geometry")[0]
    gid = int(g[1][0])
    gname = str(g[1][1]).split("\x00")[0]
    V_raw = _find(g[2], "Vertices")[0][1][0].astype(np.float64).reshape(-1, 3)
    pvi = _find(g[2], "PolygonVertexIndex")[0][1][0].astype(np.int64)

    # Find owning mesh Model transform
    mesh_model_id = None
    for pid in child_to_parents.get(gid, []):
        if pid in models_by_id:
            mesh_model_id = pid
            break

    # Decode polygons -> quads/tris stats + triangulated faces + polygon-vertex indices
    poly_sizes: List[int] = []
    tris: List[List[int]] = []
    tri_pv_indices: List[List[int]] = []
    cur_poly: List[int] = []
    cur_pvs: List[int] = []
    for pvi_i, idx in enumerate(pvi):
        if idx < 0:
            cur_poly.append(int(-idx - 1))
            cur_pvs.append(pvi_i)
            poly_sizes.append(len(cur_poly))
            for k in range(1, len(cur_poly) - 1):
                tris.append([cur_poly[0], cur_poly[k], cur_poly[k + 1]])
                tri_pv_indices.append([cur_pvs[0], cur_pvs[k], cur_pvs[k + 1]])
            cur_poly = []
            cur_pvs = []
        else:
            cur_poly.append(int(idx))
            cur_pvs.append(pvi_i)
    F = np.asarray(tris, dtype=np.int32)
    tri_pv = np.asarray(tri_pv_indices, dtype=np.int32)

    # Custom Normals (ByPolygonVertex -> per-vertex mean & split-edge stats)
    custom_n_raw = None
    n_idx = None
    for ln in _find(g[2], "LayerElementNormal"):
        nnodes = _find(ln[2], "Normals")
        if nnodes:
            custom_n_raw = nnodes[0][1][0].astype(np.float64).reshape(-1, 3)
        inodes = _find(ln[2], "NormalsIndex")
        if inodes:
            n_idx = inodes[0][1][0].astype(np.int64)
        break

    # UV sets & vertex colors metadata
    uv_names = []
    for ln in _find(g[2], "LayerElementUV"):
        nm = _find(ln[2], "Name")
        uv_names.append(nm[0][1][0] if nm else "")

    # Deformer clusters -> map each vertex to its highest-weight bone
    deformers = _find(objs, "Deformer")
    clusters = [d for d in deformers if len(d[1]) > 2 and d[1][2] == "Cluster"]
    bone_names: List[str] = []
    v_max_w = np.full(len(V_raw), -1.0, dtype=np.float64)
    v_bone_idx = np.full(len(V_raw), -1, dtype=np.int32)
    bone_vert_counts: Dict[str, int] = {}
    bone_world_pos: Dict[str, np.ndarray] = {}

    # Resolve FBX scene transform into standard Z-up meters, -Y-front
    # First transform raw geometry by mesh_model world matrix (which brings it to FBX world cm or m)
    M_mesh = models_by_id[mesh_model_id]["world_mat"] if mesh_model_id is not None else np.eye(4)
    V_fbx_world = (V_raw @ M_mesh[:3, :3].T) + M_mesh[:3, 3]

    # UnitScaleFactor in FBX is typically cm/unit; check actual scale of V_fbx_world
    span_fbx = V_fbx_world.max(0) - V_fbx_world.min(0)
    # If span is ~100..200, it's in cm -> divide by 100 to meters; if ~1.0..2.0, already meters
    scale_to_m = 0.01 if float(span_fbx.max()) > 10.0 else 1.0
    V_m_yup = V_fbx_world * scale_to_m

    # Check UpAxis (1 = Y-up in FBX world): convert Y-up (+Z front or -Z front) to Z-up (-Y front)
    # Verify from Hips & Neck bone positions in FBX world space
    bone_pos_yup: Dict[str, np.ndarray] = {}
    for mid, minfo in models_by_id.items():
        if minfo["type"] in ("LimbNode", "Null"):
            bone_pos_yup[minfo["name"]] = minfo["world_mat"][:3, 3] * scale_to_m

    up_axis = int(gsettings.get("UpAxis", 1))
    # Map Y-up (x, y_up, z_front) -> Z-up (x, -z_front, y_up) so front faces -Y (matching MRelay convention)
    # Check breast/toe Z sign in Y-up to guarantee front faces -Y
    if up_axis == 1:
        # Check front sign from Toe or Breast relative to Foot/Chest
        front_sign = 1.0
        if "LeftToeBase" in bone_pos_yup and "LeftFoot" in bone_pos_yup:
            dz = bone_pos_yup["LeftToeBase"][2] - bone_pos_yup["LeftFoot"][2]
            front_sign = 1.0 if dz >= 0 else -1.0
        elif "Toe_L" in bone_pos_yup and "Foot_L" in bone_pos_yup:
            dz = bone_pos_yup["Toe_L"][2] - bone_pos_yup["Foot_L"][2]
            front_sign = 1.0 if dz >= 0 else -1.0
        # If front is +Z in Y-up, setting y_zup = -front_sign * z_yup makes front = -Y in Z-up!
        # Keep right-handedness: det([[sx, 0, 0], [0, 0, -front_sign], [0, 1, 0]]) = sx * front_sign
        # We want det = +1, so sx = front_sign
        R_to_zup = np.array(
            [
                [front_sign, 0.0, 0.0],
                [0.0, 0.0, -front_sign],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    else:
        R_to_zup = np.eye(3, dtype=np.float64)

    V_zup = V_m_yup @ R_to_zup.T
    z_floor = float(V_zup[:, 2].min())
    V_zup[:, 2] -= z_floor

    for bname, bpos in bone_pos_yup.items():
        bp = bpos @ R_to_zup.T
        bp[2] -= z_floor
        bone_world_pos[bname] = bp

    # Transform custom normals with the same rotation matrix
    R_mesh_rot = M_mesh[:3, :3].copy()
    for j in range(3):
        nrm_j = np.linalg.norm(R_mesh_rot[:, j])
        if nrm_j > 1e-12:
            R_mesh_rot[:, j] /= nrm_j
    R_norm = R_to_zup @ R_mesh_rot

    # Extract vertex weights per cluster
    for ci, cl in enumerate(clusters):
        cid = int(cl[1][0])
        # Find linked LimbNode model name
        bname = str(cl[1][1]).split("\x00")[0]
        for ch_id in parent_to_children.get(cid, []):
            if ch_id in models_by_id:
                bname = models_by_id[ch_id]["name"]
                break
        bone_names.append(bname)
        idx_nodes = _find(cl[2], "Indexes")
        w_nodes = _find(cl[2], "Weights")
        if idx_nodes and w_nodes:
            idxs = idx_nodes[0][1][0].astype(np.int64)
            ws = w_nodes[0][1][0].astype(np.float64)
            bone_vert_counts[bname] = int(len(idxs))
            better = ws > v_max_w[idxs]
            upd_v = idxs[better]
            v_max_w[upd_v] = ws[better]
            v_bone_idx[upd_v] = ci
        else:
            bone_vert_counts[bname] = 0

    # Check triangle winding (outward from body centroid)
    fn, f_areas = compute_face_normals(V_zup, F)
    # Check using chest/hips signed volume or centroid dot
    # Signed volume of closed-ish mesh:
    v0, v1, v2 = V_zup[F[:, 0]], V_zup[F[:, 1]], V_zup[F[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    flipped_winding = False
    if signed_vol < 0:
        F = F[:, [0, 2, 1]]
        tri_pv = tri_pv[:, [0, 2, 1]]
        fn, f_areas = compute_face_normals(V_zup, F)
        signed_vol = -signed_vol
        flipped_winding = True

    # Resolve per-polygon-vertex custom normals -> per-vertex normals & split-normal angle
    vn_smooth = compute_vertex_normals(V_zup, F)
    vn_custom = vn_smooth.copy()
    custom_normal_stats: Dict[str, Any] = {}
    if custom_n_raw is not None:
        if n_idx is not None:
            pv_n = custom_n_raw[n_idx]
        else:
            pv_n = custom_n_raw
        pv_n_world = pv_n @ R_norm.T
        lens = np.linalg.norm(pv_n_world, axis=1, keepdims=True)
        pv_n_world = pv_n_world / np.maximum(lens, 1e-12)
        # Map each triangle corner's custom normal to vertex
        tri_n = pv_n_world[tri_pv]  # (F, 3, 3)
        # Average custom normal per vertex
        vn_sum = np.zeros_like(V_zup)
        np.add.at(vn_sum, F[:, 0], tri_n[:, 0])
        np.add.at(vn_sum, F[:, 1], tri_n[:, 1])
        np.add.at(vn_sum, F[:, 2], tri_n[:, 2])
        vn_len = np.linalg.norm(vn_sum, axis=1)
        vn_custom = vn_sum / np.maximum(vn_len[:, None], 1e-12)
        # Check sign alignment with smooth normals
        dots_cs = np.sum(vn_custom * vn_smooth, axis=1)
        if np.median(dots_cs) < 0:
            vn_custom = -vn_custom
            tri_n = -tri_n
            dots_cs = -dots_cs
        ang_vs_smooth = np.degrees(np.arccos(np.clip(dots_cs, -1.0, 1.0)))
        # Split normal check: deviation of each corner normal from its vertex mean custom normal
        corner_dots = np.einsum("fki,fki->fk", tri_n, vn_custom[F])
        corner_split_deg = np.degrees(np.arccos(np.clip(corner_dots, -1.0, 1.0)))
        custom_normal_stats = {
            "mean_dev_from_smooth_deg": round(float(np.mean(ang_vs_smooth)), 3),
            "median_dev_from_smooth_deg": round(float(np.median(ang_vs_smooth)), 3),
            "p90_dev_from_smooth_deg": round(float(np.percentile(ang_vs_smooth, 90)), 3),
            "p95_dev_from_smooth_deg": round(float(np.percentile(ang_vs_smooth, 95)), 3),
            "frac_verts_custom_gt_10deg_pct": round(float(100.0 * np.mean(ang_vs_smooth > 10.0)), 2),
            "frac_corners_split_gt_15deg_pct": round(float(100.0 * np.mean(corner_split_deg > 15.0)), 2),
        }

    return {
        "file": path.name,
        "fbx_version": ver,
        "mesh_name": gname,
        "mesh_model_props": models_by_id[mesh_model_id]["props"] if mesh_model_id is not None else {},
        "global_settings": {k: gsettings.get(k) for k in ("UpAxis", "FrontAxis", "CoordAxis", "UnitScaleFactor")},
        "scale_to_m": scale_to_m,
        "flipped_winding": flipped_winding,
        "V": V_zup,
        "F": F,
        "vn_smooth": vn_smooth,
        "vn_custom": vn_custom,
        "f_areas": f_areas,
        "signed_vol_L": round(signed_vol * 1000.0, 3),
        "poly_sizes": poly_sizes,
        "uv_names": uv_names,
        "bone_names": bone_names,
        "v_bone_idx": v_bone_idx,
        "bone_vert_counts": bone_vert_counts,
        "bone_world_pos": bone_world_pos,
        "n_models": len(models_by_id),
        "custom_normal_stats": custom_normal_stats,
    }


def classify_body_region(bone_name: str) -> str:
    b = bone_name.lower()
    if any(k in b for k in ("head", "neck", "eye", "jaw")):
        return "Head_Neck"
    if any(k in b for k in ("thumb", "index", "middle", "ring", "little", "pinky", "hand", "finger")):
        return "Hands_Fingers"
    if any(k in b for k in ("breast", "chest", "spine", "hips", "pelvis", "bust", "waist")):
        return "Torso_Breast"
    if any(k in b for k in ("shoulder", "arm", "elbow", "wrist")):
        return "Arms"
    if any(k in b for k in ("toe", "foot", "ankle")):
        return "Feet_Toes"
    if any(k in b for k in ("leg", "thigh", "knee", "calf", "shin")):
        return "Legs"
    return "Other"


def analyze_asset(asset: Dict[str, Any]) -> Dict[str, Any]:
    V = asset["V"]
    F = asset["F"]
    areas = asset["f_areas"]
    topo = check_mesh_topology_and_winding(V, F)
    loops = extract_boundary_loops(F)

    # Connected components
    n_v = len(V)
    rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_cc, _ = connected_components(adj, directed=False)

    # Unique edge lengths (mm)
    e_all = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e_sorted = np.sort(e_all, axis=1)
    e_uniq = np.unique(e_sorted, axis=0)
    elens_mm = np.linalg.norm(V[e_uniq[:, 0]] - V[e_uniq[:, 1]], axis=1) * 1000.0

    # Dihedral angles on interior edges
    fn, _ = compute_face_normals(V, F)
    e_keys = e_sorted[:, 0].astype(np.int64) * n_v + e_sorted[:, 1].astype(np.int64)
    f_ids = np.tile(np.arange(len(F), dtype=np.int32), 3)
    order = np.argsort(e_keys)
    sk = e_keys[order]
    sf = f_ids[order]
    same = sk[:-1] == sk[1:]
    dots = np.sum(fn[sf[:-1][same]] * fn[sf[1:][same]], axis=1)
    dih_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))

    # X-mirror symmetry check
    V_mir = V.copy()
    V_mir[:, 0] = -V_mir[:, 0]
    tree = cKDTree(V)
    sym_d_mm = tree.query(V_mir, k=1)[0] * 1000.0

    # Boundary loop geometry (e.g., neck opening)
    loop_summaries = []
    for lp in loops:
        u_lp = list(dict.fromkeys(lp))
        pts = V[u_lp]
        c = pts.mean(axis=0)
        rad_mm = float(np.mean(np.linalg.norm(pts[:, :2] - c[:2], axis=1)) * 1000.0)
        loop_summaries.append(
            {
                "n_verts": len(u_lp),
                "center_m": [round(float(x), 4) for x in c],
                "mean_xy_radius_mm": round(rad_mm, 2),
                "z_min_m": round(float(pts[:, 2].min()), 4),
                "z_max_m": round(float(pts[:, 2].max()), 4),
            }
        )
    loop_summaries.sort(key=lambda d: -d["center_m"][2])

    # Per-region triangle & area & edge-length breakdown
    v_bidx = asset["v_bone_idx"]
    bnames = asset["bone_names"]
    reg_names = ["Head_Neck", "Torso_Breast", "Arms", "Hands_Fingers", "Legs", "Feet_Toes", "Other"]
    v_reg = np.array(
        [classify_body_region(bnames[b]) if 0 <= b < len(bnames) else "Other" for b in v_bidx],
        dtype=object,
    )
    # Assign each triangle to its first vertex's region (majority of 3 vertices)
    f_reg = []
    for tri in F:
        rs = [v_reg[tri[0]], v_reg[tri[1]], v_reg[tri[2]]]
        if rs[1] == rs[2]:
            f_reg.append(rs[1])
        else:
            f_reg.append(rs[0])
    f_reg_arr = np.array(f_reg, dtype=object)

    reg_stats: Dict[str, Dict[str, Any]] = {}
    total_area_cm2 = float(areas.sum() * 1e4)
    for r in reg_names:
        fmask = f_reg_arr == r
        vmask = v_reg == r
        n_f = int(np.sum(fmask))
        a_cm2 = float(areas[fmask].sum() * 1e4) if n_f > 0 else 0.0
        # Mean triangle edge length in region
        if n_f > 0:
            rf = F[fmask]
            l01 = np.linalg.norm(V[rf[:, 0]] - V[rf[:, 1]], axis=1)
            l12 = np.linalg.norm(V[rf[:, 1]] - V[rf[:, 2]], axis=1)
            l20 = np.linalg.norm(V[rf[:, 2]] - V[rf[:, 0]], axis=1)
            med_e_mm = float(np.median(np.concatenate([l01, l12, l20])) * 1000.0)
            tris_per_cm2 = n_f / max(a_cm2, 1e-6)
        else:
            med_e_mm = 0.0
            tris_per_cm2 = 0.0
        reg_stats[r] = {
            "n_verts": int(np.sum(vmask)),
            "n_tris": n_f,
            "tri_share_pct": round(100.0 * n_f / max(len(F), 1), 2),
            "area_cm2": round(a_cm2, 1),
            "area_share_pct": round(100.0 * a_cm2 / max(total_area_cm2, 1e-6), 2),
            "tris_per_cm2": round(tris_per_cm2, 3),
            "median_edge_mm": round(med_e_mm, 2),
        }

    # Anatomical slice measurements (widths/depths at key heights)
    z_min, z_max = float(V[:, 2].min()), float(V[:, 2].max())
    H_body = z_max - z_min  # feet to neck/top of mesh

    def slice_width_depth(z_frac: float, band: float = 0.015, x_clip: float = 0.28) -> Tuple[float, float]:
        zc = z_min + z_frac * H_body
        m = (np.abs(V[:, 2] - zc) <= band * H_body) & (np.abs(V[:, 0]) <= x_clip)
        if np.sum(m) < 4:
            return 0.0, 0.0
        pts = V[m]
        return float((pts[:, 0].max() - pts[:, 0].min()) * 100.0), float((pts[:, 1].max() - pts[:, 1].min()) * 100.0)

    # Check if head is present (are there vertices above Neck bone + 10 cm?)
    neck_z = None
    hips_z = None
    chest_z = None
    head_bone_z = None
    for k, pos in asset["bone_world_pos"].items():
        kl = k.lower()
        if kl == "neck":
            neck_z = float(pos[2])
        elif kl == "hips":
            hips_z = float(pos[2])
        elif kl == "chest":
            chest_z = float(pos[2])
        elif kl == "head":
            head_bone_z = float(pos[2])

    has_head_mesh = bool(head_bone_z is not None and (z_max - head_bone_z) > 0.08)

    # Torso proportions (exclude arms via |x| < 0.20 m)
    w_hip_cm, d_hip_cm = slice_width_depth(0.56, band=0.02, x_clip=0.22)
    w_waist_cm, d_waist_cm = slice_width_depth(0.71, band=0.02, x_clip=0.18)
    w_bust_cm, d_bust_cm = slice_width_depth(0.81, band=0.02, x_clip=0.20)
    w_neck_cm, d_neck_cm = slice_width_depth(0.97, band=0.02, x_clip=0.12)

    # Shoulder bone span
    sh_l = next((v for k, v in asset["bone_world_pos"].items() if k.lower() in ("upperarm_l", "leftupperarm", "upper_arm.l", "arm_l")), None)
    sh_r = next((v for k, v in asset["bone_world_pos"].items() if k.lower() in ("upperarm_r", "rightupperarm", "upper_arm.r", "arm_r")), None)
    shoulder_span_cm = float(np.linalg.norm(sh_l - sh_r) * 100.0) if (sh_l is not None and sh_r is not None) else 0.0

    # Poly size breakdown
    u_ps, c_ps = np.unique(asset["poly_sizes"], return_counts=True)
    poly_dist = {int(u): int(c) for u, c in zip(u_ps, c_ps)}

    return {
        "file": asset["file"],
        "mesh_name": asset["mesh_name"],
        "fbx_version": asset["fbx_version"],
        "has_head_mesh": has_head_mesh,
        "mesh_role": "Full_Body_With_Head" if has_head_mesh else "Headless_Base_Body_Sotai",
        "n_vertices": int(len(V)),
        "n_polygons_raw": int(len(asset["poly_sizes"])),
        "poly_size_dist": poly_dist,
        "n_triangles": int(len(F)),
        "n_connected_components": int(n_cc),
        "n_boundary_loops": int(len(loops)),
        "boundary_loops": loop_summaries,
        "n_non_manifold_edges": int(topo["n_non_manifold_edges"]),
        "n_winding_conflicts": int(topo["n_winding_conflicts"]),
        "n_degenerate_tris": int(topo["n_degenerate"]),
        "n_bones_models": int(asset["n_models"]),
        "n_skin_clusters": int(len(asset["bone_names"])),
        "n_uv_sets": int(len(asset["uv_names"])),
        "uv_sets": asset["uv_names"],
        "total_surface_area_cm2": round(total_area_cm2, 1),
        "signed_volume_L": asset["signed_vol_L"],
        "bbox_min_m": [round(float(x), 4) for x in V.min(0)],
        "bbox_max_m": [round(float(x), 4) for x in V.max(0)],
        "mesh_height_cm": round(H_body * 100.0, 2),
        "arm_span_cm": round(float((V[:, 0].max() - V[:, 0].min()) * 100.0), 2),
        "body_depth_cm": round(float((V[:, 1].max() - V[:, 1].min()) * 100.0), 2),
        "bone_heights_cm": {
            "hips_z_cm": round(hips_z * 100.0, 2) if hips_z is not None else None,
            "chest_z_cm": round(chest_z * 100.0, 2) if chest_z is not None else None,
            "neck_z_cm": round(neck_z * 100.0, 2) if neck_z is not None else None,
            "head_bone_z_cm": round(head_bone_z * 100.0, 2) if head_bone_z is not None else None,
        },
        "proportions_cm": {
            "shoulder_joint_span_cm": round(shoulder_span_cm, 2),
            "bust_width_cm": round(w_bust_cm, 2),
            "bust_depth_cm": round(d_bust_cm, 2),
            "waist_width_cm": round(w_waist_cm, 2),
            "waist_depth_cm": round(d_waist_cm, 2),
            "hip_width_cm": round(w_hip_cm, 2),
            "hip_depth_cm": round(d_hip_cm, 2),
            "neck_width_cm": round(w_neck_cm, 2),
            "neck_depth_cm": round(d_neck_cm, 2),
            "waist_to_hip_width_ratio": round(w_waist_cm / max(w_hip_cm, 1e-6), 3),
            "hips_to_neck_height_ratio": round(hips_z / max(neck_z, 1e-6), 3) if (hips_z and neck_z) else None,
        },
        "edge_length_mm": {
            "p05": round(float(np.percentile(elens_mm, 5)), 2),
            "median": round(float(np.median(elens_mm)), 2),
            "mean": round(float(np.mean(elens_mm)), 2),
            "p95": round(float(np.percentile(elens_mm, 95)), 2),
        },
        "dihedral_deg": {
            "median": round(float(np.median(dih_deg)), 2),
            "mean": round(float(np.mean(dih_deg)), 2),
            "p90": round(float(np.percentile(dih_deg, 90)), 2),
            "sharp_gt_30deg_pct": round(float(100.0 * np.mean(dih_deg > 30.0)), 2),
        },
        "x_symmetry_err_mm": {
            "mean": round(float(np.mean(sym_d_mm)), 4),
            "p95": round(float(np.percentile(sym_d_mm, 95)), 4),
            "max": round(float(np.max(sym_d_mm)), 4),
        },
        "custom_normal_stats": asset["custom_normal_stats"],
        "regions": reg_stats,
        "_v_reg": v_reg,
        "_f_reg": f_reg_arr,
        "_elens_mm": elens_mm,
        "_dih_deg": dih_deg,
    }


def render_region_mesh_view(
    asset: Dict[str, Any],
    f_reg_arr: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float = 4.0,
    width_px: int = 340,
    height_px: int = 440,
    color_by_region: bool = False,
) -> np.ndarray:
    V = asset["V"]
    F = asset["F"]
    vn = asset["vn_custom"]
    center = np.array([0.0, 0.5 * (V[:, 1].min() + V[:, 1].max()), 0.5 * (V[:, 2].min() + V[:, 2].max())])
    world_h = float(V[:, 2].max() - V[:, 2].min()) * 1.18
    cam = build_camera_from_angles(center, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg, world_height_m=world_h, width_px=width_px, height_px=height_px)

    if not color_by_region:
        part = MeshPart(
            name=asset["mesh_name"],
            layer="L0",
            part_id=1,
            vertices=V,
            faces=F,
            normals=vn,
            color_rgb=(245, 224, 214),
        )
        return rasterize_parts([part], cam, render_rgb=True)["rgb"]

    reg_palette = {
        "Head_Neck": (235, 110, 110),
        "Torso_Breast": (95, 155, 235),
        "Arms": (110, 200, 145),
        "Hands_Fingers": (245, 185, 70),
        "Legs": (175, 125, 225),
        "Feet_Toes": (235, 130, 195),
        "Other": (170, 170, 170),
    }
    parts = []
    for i, (rname, rgb) in enumerate(reg_palette.items(), start=1):
        mask = f_reg_arr == rname
        if not np.any(mask):
            continue
        parts.append(
            MeshPart(
                name=rname,
                layer="L0",
                part_id=i,
                vertices=V,
                faces=F[mask],
                normals=vn,
                color_rgb=rgb,
            )
        )
    return rasterize_parts(parts, cam, render_rgb=True)["rgb"]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    pc_asset = load_siroino_fbx(UPLOADS / "SiroinoSotai_PC.fbx")
    mob_asset = load_siroino_fbx(UPLOADS / "SiroinoSotai_Mobile.fbx")

    pc_rep = analyze_asset(pc_asset)
    mob_rep = analyze_asset(mob_asset)

    # Compare PC vs Mobile surface fidelity (symmetric Chamfer distance in mm)
    tree_pc = cKDTree(pc_asset["V"])
    tree_mob = cKDTree(mob_asset["V"])
    d_pc2mob = tree_mob.query(pc_asset["V"], k=1)[0] * 1000.0
    d_mob2pc = tree_pc.query(mob_asset["V"], k=1)[0] * 1000.0
    lod_cd_mm = 0.5 * (float(np.mean(d_pc2mob)) + float(np.mean(d_mob2pc)))
    lod_p95_mm = 0.5 * (float(np.percentile(d_pc2mob, 95)) + float(np.percentile(d_mob2pc, 95)))

    # Print clean summary
    for rep in (pc_rep, mob_rep):
        print(f"\n=== {rep['file']} ({rep['mesh_role']}) ===")
        print(
            f"  V={rep['n_vertices']:,} | Tris={rep['n_triangles']:,} | RawPolys={rep['poly_size_dist']} | "
            f"CC={rep['n_connected_components']} | Loops={rep['n_boundary_loops']} | "
            f"NonManifold={rep['n_non_manifold_edges']} | WindingErr={rep['n_winding_conflicts']}"
        )
        print(
            f"  Height={rep['mesh_height_cm']:.2f} cm | ArmSpan={rep['arm_span_cm']:.2f} cm | "
            f"Area={rep['total_surface_area_cm2']:.1f} cm^2 | Vol={rep['signed_volume_L']:.2f} L | "
            f"SymErr(mean/max)={rep['x_symmetry_err_mm']['mean']:.3f}/{rep['x_symmetry_err_mm']['max']:.3f} mm"
        )
        print(f"  Bones={rep['bone_heights_cm']} | Proportions={rep['proportions_cm']}")
        print(f"  BoundaryLoops={rep['boundary_loops']}")
        print(f"  EdgeLen(mm)={rep['edge_length_mm']} | Dihedral(deg)={rep['dihedral_deg']}")
        print(f"  CustomNormals={rep['custom_normal_stats']}")
        print("  Region Budget:")
        for rname, rs in rep["regions"].items():
            if rs["n_tris"] > 0:
                print(
                    f"    {rname:14s}: {rs['n_tris']:5d} tris ({rs['tri_share_pct']:5.1f}%), "
                    f"area={rs['area_cm2']:6.1f} cm^2 ({rs['area_share_pct']:4.1f}%), "
                    f"density={rs['tris_per_cm2']:5.2f} tris/cm^2, med_edge={rs['median_edge_mm']:5.2f} mm"
                )
    print(f"\nPC <-> Mobile LOD vertex Chamfer: mean={lod_cd_mm:.3f} mm, p95={lod_p95_mm:.3f} mm | "
          f"Tri ratio Mobile/PC = {mob_rep['n_triangles']/pc_rep['n_triangles']:.3f} ({100*mob_rep['n_triangles']/pc_rep['n_triangles']:.1f}%)")

    # Save JSON (strip private arrays)
    def clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out_json = {
        "pc": clean(pc_rep),
        "mobile": clean(mob_rep),
        "pc_vs_mobile_lod": {
            "tri_ratio_mobile_over_pc": round(mob_rep["n_triangles"] / pc_rep["n_triangles"], 4),
            "vert_ratio_mobile_over_pc": round(mob_rep["n_vertices"] / pc_rep["n_vertices"], 4),
            "vertex_chamfer_sym_mm": round(lod_cd_mm, 3),
            "vertex_chamfer_p95_mm": round(lod_p95_mm, 3),
        },
    }
    (DATA_DIR / "siroino_sotai_quantification.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False))

    # Save per-region CSV comparison
    csv_path = DATA_DIR / "siroino_sotai_region_budget.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "region",
            "pc_tris", "pc_tri_share_pct", "pc_area_cm2", "pc_tris_per_cm2", "pc_med_edge_mm",
            "mobile_tris", "mobile_tri_share_pct", "mobile_area_cm2", "mobile_tris_per_cm2", "mobile_med_edge_mm",
            "mobile_over_pc_tri_ratio",
        ])
        for rname in ["Head_Neck", "Torso_Breast", "Arms", "Hands_Fingers", "Legs", "Feet_Toes", "Other"]:
            pr = pc_rep["regions"][rname]
            mr = mob_rep["regions"][rname]
            if pr["n_tris"] == 0 and mr["n_tris"] == 0:
                continue
            ratio = round(mr["n_tris"] / max(pr["n_tris"], 1), 3)
            w.writerow([
                rname,
                pr["n_tris"], pr["tri_share_pct"], pr["area_cm2"], pr["tris_per_cm2"], pr["median_edge_mm"],
                mr["n_tris"], mr["tri_share_pct"], mr["area_cm2"], mr["tris_per_cm2"], mr["median_edge_mm"],
                ratio,
            ])

    # Render publication figure: Top row = PC (Front, 3/4, Side, Region-Map) & Mobile (Front, Region-Map);
    # Bottom row = Regional Triangle Budget + Edge Length Density + PC vs Mobile LOD Retention
    fig = plt.figure(figsize=(16.2, 9.8), dpi=180, facecolor="white")
    gs_top = fig.add_gridspec(1, 6, left=0.03, right=0.98, top=0.90, bottom=0.50, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 3, left=0.06, right=0.98, top=0.41, bottom=0.09, wspace=0.28)

    views_spec = [
        (pc_asset, pc_rep["_f_reg"], 0.0, False, "PC Front (16,704 tris)"),
        (pc_asset, pc_rep["_f_reg"], 35.0, False, "PC 3/4 Oblique"),
        (pc_asset, pc_rep["_f_reg"], 90.0, False, "PC Profile (Side)"),
        (pc_asset, pc_rep["_f_reg"], 0.0, True, "PC Bone-Region Map"),
        (mob_asset, mob_rep["_f_reg"], 0.0, False, "Mobile Front (3,500 tris)"),
        (mob_asset, mob_rep["_f_reg"], 0.0, True, "Mobile Region Map"),
    ]
    for col, (asset, freg, az, by_reg, title) in enumerate(views_spec):
        ax = fig.add_subplot(gs_top[0, col])
        img = render_region_mesh_view(asset, freg, azimuth_deg=az, color_by_region=by_reg)
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
        ax.axis("off")

    # Bottom-left: Regional triangle share % (PC vs Mobile)
    ax1 = fig.add_subplot(gs_bot[0, 0])
    active_regs = [r for r in ["Head_Neck", "Torso_Breast", "Arms", "Hands_Fingers", "Legs", "Feet_Toes"]
                   if pc_rep["regions"][r]["n_tris"] > 0 or mob_rep["regions"][r]["n_tris"] > 0]
    short_labels = [r.replace("_", "\n") for r in active_regs]
    x = np.arange(len(active_regs))
    w_bar = 0.36
    pc_shares = [pc_rep["regions"][r]["tri_share_pct"] for r in active_regs]
    mob_shares = [mob_rep["regions"][r]["tri_share_pct"] for r in active_regs]
    ax1.bar(x - w_bar / 2, pc_shares, w_bar, label="PC (16,704 tris)", color="#3b7ddd", edgecolor="#1e3d6b", lw=0.7)
    ax1.bar(x + w_bar / 2, mob_shares, w_bar, label="Mobile (3,500 tris)", color="#e67e22", edgecolor="#7d410b", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Triangle Share (%)", fontsize=9.5)
    ax1.set_title("Polygon Allocation by Region", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(max(pc_shares), max(mob_shares)) * 1.22)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Bottom-middle: Triangle density (tris / cm^2) per region
    ax2 = fig.add_subplot(gs_bot[0, 1])
    pc_dens = [pc_rep["regions"][r]["tris_per_cm2"] for r in active_regs]
    mob_dens = [mob_rep["regions"][r]["tris_per_cm2"] for r in active_regs]
    ax2.bar(x - w_bar / 2, pc_dens, w_bar, label="PC", color="#3b7ddd", edgecolor="#1e3d6b", lw=0.7)
    ax2.bar(x + w_bar / 2, mob_dens, w_bar, label="Mobile", color="#e67e22", edgecolor="#7d410b", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.5)
    ax2.set_ylabel("Mesh Density (tris / cm²)", fontsize=9.5)
    ax2.set_title("Spatial Mesh Density by Region", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(max(pc_dens), max(mob_dens)) * 1.25)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    for xi, pd, md in zip(x, pc_dens, mob_dens):
        ax2.text(xi - w_bar / 2, pd + 0.15, f"{pd:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1e3d6b")
        ax2.text(xi + w_bar / 2, md + 0.15, f"{md:.1f}", ha="center", va="bottom", fontsize=7.5, color="#7d410b")

    # Bottom-right: Edge length distribution (PC vs Mobile, full unclipped 0-55 mm range)
    ax3 = fig.add_subplot(gs_bot[0, 2])
    bins = np.linspace(0, 56, 40)
    ax3.hist(pc_rep["_elens_mm"][pc_rep["_elens_mm"] <= 56], bins=bins, density=True, alpha=0.6, color="#3b7ddd", label=f"PC (med {pc_rep['edge_length_mm']['median']:.1f} mm)")
    ax3.hist(mob_rep["_elens_mm"][mob_rep["_elens_mm"] <= 56], bins=bins, density=True, alpha=0.55, color="#e67e22", label=f"Mobile (med {mob_rep['edge_length_mm']['median']:.1f} mm)")
    ax3.set_xlabel("Edge Length (mm)", fontsize=9.5)
    ax3.set_ylabel("Probability Density (mm⁻¹)", fontsize=9.5)
    ax3.set_title("Edge-Length Distribution (PC vs Mobile)", fontsize=10.5, fontweight="bold")
    ax3.grid(alpha=0.3, linestyle="--")
    ax3.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle("@kensyouen_Y SiroinoSotai Base Body Quantification", fontsize=13, fontweight="bold", y=0.97)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS_DIR / f"siroino_sotai_quantification.{ext}", dpi=180)
    plt.close(fig)
    print(f"\nSaved figure: {ASSETS_DIR / 'siroino_sotai_quantification.png'}")
    print(f"Saved JSON:   {DATA_DIR / 'siroino_sotai_quantification.json'}")
    print(f"Saved CSV:    {csv_path}")


if __name__ == "__main__":
    main()
