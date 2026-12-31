#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Head-Removed Hair-Only Quantitative Surface & Feature Forensic Audit (n=6 GT VRMs).

Isolates pure 3D hair geometry (head, face, body, and garments strictly removed) for all 6
ground-truth VRM characters and compares them directly against Unit 3 v2.2 reconstructed hair:
  1. Connected Hair-Card / Surface Component Count (welded at 0.1 mm to ignore UV seams),
     stratified into Macro (>=40 cm^2), Medium (10-40 cm^2), and Fine (<10 cm^2) cards.
  2. Total Surface Area, Convex-Hull Area, Multi-Layer Stacking Ratio, Card Aspect Ratio,
     and Sharp-Crease Dihedral Density (>30 deg).
  3. Head-Removed 3D Geometric Accuracy (both world-frame and head-center-aligned):
     Bidirectional Chamfer Distance (mm), HD95 (mm), F-Score @ 5 mm / 10 mm, Surface Normal
     Consistency & Angular Error (deg), plus Front-Bangs-Zone Chamfer Distance.
  4. Head-Removed 2D Hair-Only Feature Alignment across 5 views:
     Hair-Only 5-View IoU, Front Bangs Tip Profile Correlation r(x), and Internal Layered
     Depth-Discontinuity Edge Density.
  5. Cross-Character Template-Collapse Audit (6x6 pairwise Chamfer matrix, diversity ratio,
     and Rank-1 character identity retrieval accuracy).
"""

from __future__ import annotations

import csv
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path("/home/sandbox/workspace/mrelay_research")
MODELS_DIR = Path("/home/sandbox/workspace/.scratch/sprint9_models")
DS_DIR = ROOT / "data" / "anime3d_gt_dataset"
MESH_DIR = ROOT / "assets" / "unit_pipeline_meshes"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"

sys.path.insert(0, str(ROOT))
from unit_pipeline.geom_core import (  # noqa: E402
    MeshPart,
    compute_mask_iou,
    compute_vertex_normals,
    rasterize_parts,
)
from unit_pipeline.unit0_decomposer import PART_HAIR, VIEWS_5  # noqa: E402

CHARS = [
    "Anima_SampleA",
    "Anima_SampleB",
    "Anima_SampleC",
    "SeedSan_VRM1",
    "Sharp_Moonlight",
    "TwistSample_VRM1",
]


# ---------------------------------------------------------------------------
# 1. Exact VRM / glTF Hair-Only Extractor (Head/Body/Cloth Removed)
# ---------------------------------------------------------------------------
def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }[acc["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    count = acc["count"]
    stride = bv.get("byteStride", 0)
    esize = np.dtype(ctype).itemsize * nc
    if stride and stride != esize:
        out = np.empty((count, nc), dtype=ctype)
        for i in range(count):
            start = off + i * stride
            out[i] = np.frombuffer(bin_data[start : start + esize], dtype=ctype, count=nc)
        return out if nc > 1 else out.ravel()
    arr = np.frombuffer(bin_data[off : off + count * esize], dtype=ctype, count=count * nc)
    return arr.reshape(count, nc) if nc > 1 else arr


def _node_world_mats(gltf: dict) -> Dict[int, np.ndarray]:
    nodes = gltf.get("nodes", [])
    parent: Dict[int, int] = {}
    for i, n in enumerate(nodes):
        for ch in n.get("children", []):
            parent[ch] = i

    def local_mat(n: dict) -> np.ndarray:
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        T = np.eye(4)
        if "translation" in n:
            T[:3, 3] = n["translation"]
        R = np.eye(4)
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            R[:3, :3] = [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        S = np.eye(4)
        if "scale" in n:
            S[0, 0], S[1, 1], S[2, 2] = n["scale"]
        return T @ R @ S

    cache: Dict[int, np.ndarray] = {}

    def get_world(i: int) -> np.ndarray:
        if i in cache:
            return cache[i]
        M = local_mat(nodes[i])
        if i in parent:
            M = get_world(parent[i]) @ M
        cache[i] = M
        return M

    mesh_to_mat: Dict[int, np.ndarray] = {}
    for i, n in enumerate(nodes):
        if "mesh" in n:
            mesh_to_mat[n["mesh"]] = get_world(i)
    return mesh_to_mat


def load_gt_hair_only_aligned(cid: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load GT VRM hair triangles only (head/body/garment removed) aligned to dataset cameras."""
    vrm_path = MODELS_DIR / f"{cid}.vrm"
    raw = vrm_path.read_bytes()
    c0_len, _ = struct.unpack("<I4s", raw[12:20])
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    c1_len, _ = struct.unpack("<I4s", raw[c1_off : c1_off + 8])
    bin_data = raw[c1_off + 8 : c1_off + 8 + c1_len]

    mats = [m.get("name", f"mat_{i}") for i, m in enumerate(gltf.get("materials", []))]
    mesh_mats = _node_world_mats(gltf)

    all_y_min = 1e9
    hair_v_list, hair_f_list = [], []
    v_off = 0
    for mi, m in enumerate(gltf.get("meshes", [])):
        M = mesh_mats.get(mi, np.eye(4))
        mname = m.get("name", "")
        for pr in m.get("primitives", []):
            pos = _read_accessor(gltf, bin_data, pr["attributes"]["POSITION"]).astype(np.float64)
            pos = (pos @ M[:3, :3].T) + M[:3, 3]
            all_y_min = min(all_y_min, float(pos[:, 1].min()))
            mn = mats[pr.get("material", -1)] if pr.get("material", -1) >= 0 else ""
            is_hair = any(k in (mname + " " + mn).lower() for k in ["hair", "ahoge", "tail"])
            # Exclude SeedSan 'huku_bake' (cloth hairband/accessory) inside mesh 'hair' if needed? Keep hair material only
            if cid == "SeedSan_VRM1" and mn == "huku_bake":
                is_hair = False
            if not is_hair:
                continue
            idx = _read_accessor(gltf, bin_data, pr["indices"]).astype(np.int32).reshape(-1, 3)
            hair_v_list.append(pos)
            hair_f_list.append(idx + v_off)
            v_off += len(pos)

    V_raw = np.vstack(hair_v_list)
    F_raw = np.vstack(hair_f_list)

    # Auto-verify exact glTF->Z-up sign convention against GT head_front_0deg & head_left_90deg partmask
    cams = json.loads((DS_DIR / cid / "cameras_and_keypoints_2d.json").read_text())["head_views"]
    from unit_pipeline.unit0_decomposer import _load_mask  # noqa: E402
    gt_hair_front = _load_mask(DS_DIR / cid / "head_front_0deg_partmask.png") == PART_HAIR
    gt_hair_left = _load_mask(DS_DIR / cid / "head_left_90deg_partmask.png") == PART_HAIR

    best_score = -1.0
    best_V = None
    best_F = None
    best_cfg = None
    for sx, sy in [(1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, 1.0)]:
        V_cand = np.column_stack([sx * V_raw[:, 0], sy * V_raw[:, 2], V_raw[:, 1] - all_y_min])
        # Check winding handedness: det of transform [[sx,0,0],[0,0,sy],[0,1,0]] = -sx*sy
        F_cand = F_raw[:, [0, 2, 1]] if (sx * sy > 0) else F_raw.copy()
        part = MeshPart(
            name="gt_hair_probe",
            layer="L4_hair",
            part_id=PART_HAIR,
            vertices=V_cand,
            faces=F_cand,
            normals=compute_vertex_normals(V_cand, F_cand),
            region_ids=np.ones(len(F_cand), dtype=np.int32),
            color_rgb=(120, 120, 120),
        )
        r_f = rasterize_parts([part], cams["front_0deg"]["camera"], use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
        r_l = rasterize_parts([part], cams["left_90deg"]["camera"], use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
        # Note: GT partmask has face occluding rear hair, so check recall/IoU overlap
        iou_f = compute_mask_iou(r_f, gt_hair_front)
        iou_l = compute_mask_iou(r_l, gt_hair_left)
        sc = 0.5 * (iou_f + iou_l)
        if sc > best_score:
            best_score = sc
            best_V = V_cand
            best_F = F_cand
            best_cfg = {"sx": sx, "sy": sy, "align_iou_front": round(iou_f, 4), "align_iou_left": round(iou_l, 4)}

    # Also test small Z-offset refinement? Check exact z_min alignment with gt_quantization head_origin_m
    gtq = json.loads((DS_DIR / cid / "gt_quantization.json").read_text())
    best_cfg["gt_head_origin_m"] = gtq["head_origin_m"]
    best_cfg["gt_skull_h_m"] = gtq["skull_height_m"]
    return best_V, best_F, best_cfg


# ---------------------------------------------------------------------------
# 2. Load Predicted Unit 3 v2.2 Hair-Only from Exported Layered OBJ
# ---------------------------------------------------------------------------
def load_pred_hair_only(cid: str, include_scalp_backing: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    obj_path = MESH_DIR / f"{cid}_layered.obj"
    verts: List[List[float]] = []
    faces_by_group: Dict[str, List[List[int]]] = {}
    cur_g = "default"
    with obj_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("g "):
                cur_g = line[2:].strip()
                faces_by_group.setdefault(cur_g, [])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = [int(p.split("/")[0]) - 1 for p in parts]
                if len(idxs) == 3:
                    faces_by_group.setdefault(cur_g, []).append(idxs)
                elif len(idxs) > 3:
                    for k in range(1, len(idxs) - 1):
                        faces_by_group.setdefault(cur_g, []).append([idxs[0], idxs[k], idxs[k + 1]])

    V_all = np.asarray(verts, dtype=np.float64)
    hair_faces = []
    group_counts: Dict[str, int] = {}
    for gname, flist in faces_by_group.items():
        if not gname.startswith("L4_hair"):
            continue
        if (not include_scalp_backing) and ("scalp_backing" in gname):
            continue
        group_counts[gname] = len(flist)
        hair_faces.extend(flist)

    F_raw = np.asarray(hair_faces, dtype=np.int32)
    uniq, inv = np.unique(F_raw, return_inverse=True)
    V = V_all[uniq]
    F = inv.reshape(-1, 3).astype(np.int32)
    return V, F, group_counts


# ---------------------------------------------------------------------------
# 3. Topological Card / Surface Decomposition & Curvature Metrics
# ---------------------------------------------------------------------------
def analyze_hair_surfaces(V: np.ndarray, F: np.ndarray, weld_tol_m: float = 1e-4) -> Dict[str, Any]:
    """Weld UV-split coincident vertices within weld_tol_m and compute true connected hair-card stats."""
    # Spatial quantization welding (exact integer grid keys)
    q = np.round(V / weld_tol_m).astype(np.int64)
    _, uniq_idx, inv_v = np.unique(q, axis=0, return_index=True, return_inverse=True)
    Vw = V[uniq_idx]
    Fw = inv_v[F].astype(np.int32)

    # Remove degenerate triangles
    v0, v1, v2 = Vw[Fw[:, 0]], Vw[Fw[:, 1]], Vw[Fw[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = tri_areas > 1e-10
    Fw = Fw[valid]
    tri_areas = tri_areas[valid]
    tri_normals = cross[valid] / np.maximum(2.0 * tri_areas[:, None], 1e-12)

    # Build vertex adjacency from valid welded triangles -> connected components = true individual hair cards/surfaces
    n_v = len(Vw)
    rows = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2], Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    cols = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0], Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_comp, v_labels = connected_components(adj, directed=False)
    f_labels = v_labels[Fw[:, 0]]

    # Per-component (hair card) statistics
    card_areas_cm2 = []
    card_tris = []
    card_aspects = []
    card_lengths_mm = []
    # Map component IDs sorted descending by area
    comp_areas = np.bincount(f_labels, weights=tri_areas, minlength=n_comp)
    order = np.argsort(-comp_areas)
    rank_map = np.empty(n_comp, dtype=np.int32)
    rank_map[order] = np.arange(n_comp, dtype=np.int32)
    f_rank = rank_map[f_labels]

    for cid_c in order:
        fm = f_labels == cid_c
        nt = int(np.sum(fm))
        if nt < 2:
            continue
        area_cm2 = float(comp_areas[cid_c] * 1e4)
        card_areas_cm2.append(area_cm2)
        card_tris.append(nt)
        cverts = Vw[np.unique(Fw[fm])]
        if len(cverts) >= 4:
            ctr = cverts - cverts.mean(axis=0)
            cov = (ctr.T @ ctr) / len(cverts)
            evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-12))
            s1, s2 = math.sqrt(evals[-1]), math.sqrt(evals[-2])
            card_aspects.append(float(s1 / max(s2, 1e-5)))
            card_lengths_mm.append(float(2.0 * math.sqrt(3.0) * s1 * 1000.0))
        else:
            card_aspects.append(1.0)
            card_lengths_mm.append(0.0)

    card_areas_arr = np.asarray(card_areas_cm2, dtype=np.float64)
    n_cards = len(card_areas_arr)
    n_macro = int(np.sum(card_areas_arr >= 40.0))
    n_medium = int(np.sum((card_areas_arr >= 10.0) & (card_areas_arr < 40.0)))
    n_fine = int(np.sum(card_areas_arr < 10.0))

    total_area_cm2 = float(np.sum(tri_areas) * 1e4)
    try:
        hull = ConvexHull(Vw)
        hull_area_cm2 = float(hull.area * 1e4)
    except Exception:
        hull_area_cm2 = max(total_area_cm2, 1.0)
    layering_ratio = float(total_area_cm2 / max(hull_area_cm2, 1e-6))

    # Dihedral angles across interior shared edges (sharp anime blade/ridge density)
    e01 = np.sort(Fw[:, [0, 1]], axis=1)
    e12 = np.sort(Fw[:, [1, 2]], axis=1)
    e20 = np.sort(Fw[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_idx = np.tile(np.arange(len(Fw), dtype=np.int32), 3)
    ekeys = all_e[:, 0].astype(np.int64) * (n_v + 1) + all_e[:, 1].astype(np.int64)
    ord_e = np.argsort(ekeys)
    ek_s = ekeys[ord_e]
    fi_s = f_idx[ord_e]
    same = ek_s[1:] == ek_s[:-1]
    fa = fi_s[:-1][same]
    fb = fi_s[1:][same]
    dots = np.clip(np.sum(tri_normals[fa] * tri_normals[fb], axis=1), -1.0, 1.0)
    dihedral_deg = np.degrees(np.arccos(dots))
    sharp_edge_frac = float(np.mean(dihedral_deg > 30.0)) if len(dihedral_deg) > 0 else 0.0
    mean_dihedral_deg = float(np.mean(dihedral_deg)) if len(dihedral_deg) > 0 else 0.0

    # Top-1 card share (detects monolithic helmet dominance!)
    top1_area_share_pct = float(100.0 * card_areas_arr[0] / max(total_area_cm2, 1e-6)) if n_cards > 0 else 0.0

    return {
        "n_verts_raw": int(len(V)),
        "n_verts_welded": int(len(Vw)),
        "n_tris": int(len(Fw)),
        "n_cards": n_cards,
        "n_cards_macro_ge40cm2": n_macro,
        "n_cards_medium_10_40cm2": n_medium,
        "n_cards_fine_lt10cm2": n_fine,
        "total_area_cm2": round(total_area_cm2, 1),
        "convex_hull_area_cm2": round(hull_area_cm2, 1),
        "layering_ratio": round(layering_ratio, 3),
        "top1_card_area_share_pct": round(top1_area_share_pct, 1),
        "median_card_area_cm2": round(float(np.median(card_areas_arr)), 2) if n_cards else 0.0,
        "median_card_aspect": round(float(np.median(card_aspects)), 2) if card_aspects else 0.0,
        "median_card_len_mm": round(float(np.median(card_lengths_mm)), 1) if card_lengths_mm else 0.0,
        "sharp_edge_gt30deg_pct": round(100.0 * sharp_edge_frac, 1),
        "mean_dihedral_deg": round(mean_dihedral_deg, 2),
        "card_areas_cm2": [round(x, 2) for x in card_areas_cm2[:60]],
        # For visualization: welded vertices/faces + per-face component rank
        "_Vw": Vw,
        "_Fw": Fw,
        "_f_rank": f_rank,
    }


# ---------------------------------------------------------------------------
# 4. Area-Weighted Surface Point Sampling & 3D Geometric Accuracy
# ---------------------------------------------------------------------------
def sample_surface_points(
    V: np.ndarray, F: np.ndarray, n_samples: int = 12000, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > 1e-12
    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    areas = areas[valid]
    fn = cross[valid] / np.maximum(2.0 * areas[:, None], 1e-12)
    probs = areas / np.sum(areas)
    f_ids = rng.choice(len(areas), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[f_ids] + w1[:, None] * v1[f_ids] + w2[:, None] * v2[f_ids]
    nrm = fn[f_ids]
    return pts, nrm


def compute_3d_surface_metrics(
    pts_gt: np.ndarray, nrm_gt: np.ndarray, pts_pr: np.ndarray, nrm_pr: np.ndarray
) -> Dict[str, float]:
    tree_pr = cKDTree(pts_pr)
    tree_gt = cKDTree(pts_gt)
    d_gt2pr, idx_pr = tree_pr.query(pts_gt, k=1)
    d_pr2gt, idx_gt = tree_gt.query(pts_pr, k=1)

    cd_gt2pr = float(np.mean(d_gt2pr) * 1000.0)
    cd_pr2gt = float(np.mean(d_pr2gt) * 1000.0)
    cd_sym = 0.5 * (cd_gt2pr + cd_pr2gt)
    hd95 = float(max(np.percentile(d_gt2pr, 95.0), np.percentile(d_pr2gt, 95.0)) * 1000.0)

    def fscore(thr_m: float) -> Tuple[float, float, float]:
        rec = float(np.mean(d_gt2pr <= thr_m))
        prec = float(np.mean(d_pr2gt <= thr_m))
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        return prec, rec, f1

    p5, r5, f5 = fscore(0.005)
    p10, r10, f10 = fscore(0.010)

    # Normal consistency (unsigned |n_gt . n_pr| since anime cards can be double-sided thin ribbons)
    cos_gt = np.abs(np.sum(nrm_gt * nrm_pr[idx_pr], axis=1))
    cos_pr = np.abs(np.sum(nrm_pr * nrm_gt[idx_gt], axis=1))
    nc = 0.5 * (float(np.mean(cos_gt)) + float(np.mean(cos_pr)))
    ang_err = 0.5 * (
        float(np.mean(np.degrees(np.arccos(np.clip(cos_gt, 0.0, 1.0)))))
        + float(np.mean(np.degrees(np.arccos(np.clip(cos_pr, 0.0, 1.0)))))
    )
    return {
        "cd_gt2pr_mm": round(cd_gt2pr, 2),
        "cd_pr2gt_mm": round(cd_pr2gt, 2),
        "cd_sym_mm": round(cd_sym, 2),
        "hd95_mm": round(hd95, 2),
        "prec_5mm": round(p5, 3),
        "rec_5mm": round(r5, 3),
        "fscore_5mm": round(f5, 3),
        "prec_10mm": round(p10, 3),
        "rec_10mm": round(r10, 3),
        "fscore_10mm": round(f10, 3),
        "normal_cos": round(nc, 3),
        "normal_err_deg": round(ang_err, 2),
    }


# ---------------------------------------------------------------------------
# 5. Head-Removed 2D Hair-Only Feature & Bangs Profile Audit + Card Rendering
# ---------------------------------------------------------------------------
def _make_card_colored_part(Vw: np.ndarray, Fw: np.ndarray, f_rank: np.ndarray, name: str) -> MeshPart:
    return MeshPart(
        name=name,
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=Vw,
        faces=Fw,
        normals=compute_vertex_normals(Vw, Fw),
        region_ids=(f_rank + 1).astype(np.int32),
        color_rgb=(120, 120, 120),
    )


def _render_card_colored(part: MeshPart, cam: Dict[str, Any], palette: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize hair-only with head removed, colored by connected hair-card ID + simple shading."""
    out_z = rasterize_parts([part], cam, use_region_ids=True, render_rgb=False)
    out_rgb = rasterize_parts([part], cam, use_region_ids=False, render_rgb=True)
    reg = out_z["id_map"]
    mask = reg > 0
    zbuf = out_z["z_buf"]
    rgb_raw = out_rgb["rgb"].astype(np.float32)
    # Extract Lambertian shade factor from greyscale base color (120,120,120)
    shade = np.clip(rgb_raw.mean(axis=2) / 115.0, 0.45, 1.25)
    H, W = mask.shape
    img = np.full((H, W, 3), 248, dtype=np.uint8)
    ys, xs = np.where(mask)
    if len(ys) > 0:
        cids = np.clip(reg[ys, xs] - 1, 0, len(palette) - 1)
        cols = palette[cids].astype(np.float32) * shade[ys, xs, None]
        img[ys, xs] = np.clip(cols, 0, 255).astype(np.uint8)
        # Draw crisp dark card-boundary contours so every distinct hair card edge pops visually!
        reg_pad = np.pad(reg, 1, mode="edge")
        is_card_edge = mask & (
            (reg_pad[:-2, 1:-1] != reg)
            | (reg_pad[2:, 1:-1] != reg)
            | (reg_pad[1:-1, :-2] != reg)
            | (reg_pad[1:-1, 2:] != reg)
        )
        img[is_card_edge] = (img[is_card_edge].astype(np.float32) * 0.42).astype(np.uint8)
    return img, mask, zbuf


def _internal_depth_edge_density(mask: np.ndarray, zbuf: np.ndarray, jump_m: float = 0.006) -> float:
    """Fraction of hair pixels sitting on an internal sharp depth step (>jump_m) — measures layered card relief."""
    if not np.any(mask):
        return 0.0
    m = mask
    z = np.where(m, zbuf, np.nan)
    interior = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    if not np.any(interior):
        return 0.0
    zc = z[1:-1, 1:-1]
    dz = np.maximum.reduce([
        np.abs(zc - z[:-2, 1:-1]),
        np.abs(zc - z[2:, 1:-1]),
        np.abs(zc - z[1:-1, :-2]),
        np.abs(zc - z[1:-1, 2:]),
    ])
    return float(np.sum(interior & (dz > jump_m)) / max(int(np.sum(interior)), 1))


def _front_bangs_profile_correlation(
    gt_part: MeshPart, pr_part: MeshPart, cam_front: Dict[str, Any], head_cy: float
) -> Dict[str, float]:
    """Keep ONLY front-half hair (y < head_cy) so rear back-hair doesn't obscure bangs cutout; compare bangs lower tip profile."""
    def front_half(p: MeshPart) -> MeshPart:
        fc = p.vertices[p.faces].mean(axis=1)
        keep = fc[:, 1] < head_cy + 0.015
        if not np.any(keep):
            keep = np.ones(len(p.faces), dtype=bool)
        sf = p.faces[keep]
        u, inv = np.unique(sf, return_inverse=True)
        return MeshPart(
            name=p.name + "_front",
            layer="L4_hair",
            part_id=PART_HAIR,
            vertices=p.vertices[u],
            faces=inv.reshape(-1, 3).astype(np.int32),
            normals=compute_vertex_normals(p.vertices[u], inv.reshape(-1, 3).astype(np.int32)),
            region_ids=p.region_ids[keep],
            color_rgb=p.color_rgb,
        )

    m_gt = rasterize_parts([front_half(gt_part)], cam_front, use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
    m_pr = rasterize_parts([front_half(pr_part)], cam_front, use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
    front_half_iou = compute_mask_iou(m_pr, m_gt)

    # Extract lower fringe envelope across central forehead columns (middle 55% of GT front hair x-span)
    xs_gt = np.where(np.any(m_gt, axis=0))[0]
    if len(xs_gt) < 20:
        return {"front_half_hair_iou": round(front_half_iou, 3), "bangs_tip_corr_r": 0.0, "bangs_tip_mae_px": 99.0}
    x0, x1 = int(xs_gt[0]), int(xs_gt[-1])
    span = x1 - x0
    c_lo = x0 + int(0.22 * span)
    c_hi = x1 - int(0.22 * span)
    y_gt_prof, y_pr_prof = [], []
    for x in range(c_lo, c_hi):
        yg = np.where(m_gt[:, x])[0]
        yp = np.where(m_pr[:, x])[0]
        if len(yg) > 0 and len(yp) > 0:
            # First contiguous drop from top of crown (bangs fringe bottom)
            def first_drop(ys_arr: np.ndarray) -> float:
                last = int(ys_arr[0])
                for yv in ys_arr[1:]:
                    if int(yv) - last <= 4:
                        last = int(yv)
                    else:
                        break
                return float(last)
            y_gt_prof.append(first_drop(yg))
            y_pr_prof.append(first_drop(yp))
    if len(y_gt_prof) < 10:
        return {"front_half_hair_iou": round(front_half_iou, 3), "bangs_tip_corr_r": 0.0, "bangs_tip_mae_px": 99.0}
    yg_a = np.asarray(y_gt_prof)
    yp_a = np.asarray(y_pr_prof)
    if np.std(yg_a) < 1e-6 or np.std(yp_a) < 1e-6:
        corr = 0.0
    else:
        corr = float(np.corrcoef(yg_a, yp_a)[0, 1])
    mae_px = float(np.mean(np.abs(yg_a - yp_a)))
    return {
        "front_half_hair_iou": round(front_half_iou, 3),
        "bangs_tip_corr_r": round(corr, 3),
        "bangs_tip_mae_px": round(mae_px, 2),
    }


def main() -> None:
    # Distinct perceptual palette for coloring up to 256 hair cards clearly
    rng_pal = np.random.default_rng(2026)
    base_tab = (plt.cm.tab20(np.linspace(0, 1, 20))[:, :3] * 255).astype(np.uint8)
    extra = rng_pal.integers(55, 230, size=(240, 3), dtype=np.uint8)
    palette = np.vstack([base_tab, extra])

    rows: List[Dict[str, Any]] = []
    audit_json: Dict[str, Any] = {"characters": {}, "cross_character_collapse": {}}
    gt_pts_aligned: Dict[str, np.ndarray] = {}
    pr_pts_aligned: Dict[str, np.ndarray] = {}
    gallery_imgs: Dict[str, Dict[str, np.ndarray]] = {}

    for cid in CHARS:
        V_gt, F_gt, align_cfg = load_gt_hair_only_aligned(cid)
        V_pr, F_pr, pr_groups = load_pred_hair_only(cid, include_scalp_backing=True)
        V_pr_noscalp, F_pr_noscalp, _ = load_pred_hair_only(cid, include_scalp_backing=False)

        gt_surf = analyze_hair_surfaces(V_gt, F_gt, weld_tol_m=1e-4)
        pr_surf = analyze_hair_surfaces(V_pr, F_pr, weld_tol_m=1e-4)
        pr_noscalp_surf = analyze_hair_surfaces(V_pr_noscalp, F_pr_noscalp, weld_tol_m=1e-4)

        # Sample points for 3D geometric accuracy
        pts_gt, nrm_gt = sample_surface_points(gt_surf["_Vw"], gt_surf["_Fw"], n_samples=12000, seed=101)
        pts_pr, nrm_pr = sample_surface_points(pr_surf["_Vw"], pr_surf["_Fw"], n_samples=12000, seed=202)
        pts_pr_ns, nrm_pr_ns = sample_surface_points(pr_noscalp_surf["_Vw"], pr_noscalp_surf["_Fw"], n_samples=12000, seed=303)

        # 1) World-frame 3D metrics (end-to-end)
        m3d_world = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr, nrm_pr)

        # 2) Pure Hair-Only Head-Center-Aligned 3D metrics (removes Unit 1 head translation bias)
        gtq = json.loads((DS_DIR / cid / "gt_quantization.json").read_text())
        gt_ho = np.asarray(gtq["head_origin_m"], dtype=np.float64)
        gt_hc = gt_ho + np.array([0.0, 0.5 * gtq["skull_depth_m"], 0.55 * gtq["skull_height_m"]])
        # Align Pred hair centroid-top to GT crown top & head center to isolate pure shape error
        pr_crown = np.array([np.median(pts_pr[:, 0]), np.median(pts_pr[:, 1]), np.percentile(pts_pr[:, 2], 98.0)])
        gt_crown = np.array([np.median(pts_gt[:, 0]), np.median(pts_gt[:, 1]), np.percentile(pts_gt[:, 2], 98.0)])
        shift = gt_crown - pr_crown
        pts_pr_al = pts_pr + shift[None, :]
        m3d_aligned = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr_al, nrm_pr)
        m3d_noscalp = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr_ns + shift[None, :], nrm_pr_ns)

        # Front-bangs-only 3D Chamfer (y < gt_hc[1])
        m_f_gt = pts_gt[:, 1] < gt_hc[1]
        m_f_pr = pts_pr_al[:, 1] < gt_hc[1]
        m3d_front = compute_3d_surface_metrics(
            pts_gt[m_f_gt], nrm_gt[m_f_gt], pts_pr_al[m_f_pr], nrm_pr[m_f_pr]
        )

        # Store crown-normalized points for cross-character template collapse test
        gt_pts_aligned[cid] = pts_gt - gt_crown[None, :]
        pr_pts_aligned[cid] = pts_pr - pr_crown[None, :]

        # Head-removed 2D rendering across 5 views (NO HEAD!)
        cams = json.loads((DS_DIR / cid / "cameras_and_keypoints_2d.json").read_text())["head_views"]
        gt_part = _make_card_colored_part(gt_surf["_Vw"], gt_surf["_Fw"], gt_surf["_f_rank"], "gt_hair_only")
        pr_part = _make_card_colored_part(pr_surf["_Vw"], pr_surf["_Fw"], pr_surf["_f_rank"], "pr_hair_only")

        ious_5 = {}
        edge_dens_gt, edge_dens_pr = [], []
        gallery_imgs[cid] = {}
        for vname in VIEWS_5:
            cam = cams[vname]["camera"]
            im_gt, mk_gt, zb_gt = _render_card_colored(gt_part, cam, palette)
            im_pr, mk_pr, zb_pr = _render_card_colored(pr_part, cam, palette)
            ious_5[vname] = round(compute_mask_iou(mk_pr, mk_gt), 3)
            edge_dens_gt.append(_internal_depth_edge_density(mk_gt, zb_gt, jump_m=0.006))
            edge_dens_pr.append(_internal_depth_edge_density(mk_pr, zb_pr, jump_m=0.006))
            if vname in ("front_0deg", "left_90deg", "back_180deg", "oblique_30deg"):
                gallery_imgs[cid][f"gt_{vname}"] = im_gt
                gallery_imgs[cid][f"pr_{vname}"] = im_pr

        bangs_audit = _front_bangs_profile_correlation(
            gt_part, pr_part, cams["front_0deg"]["camera"], float(gt_hc[1])
        )

        row = {
            "character_id": cid,
            "gt_align_iou_front": align_cfg["align_iou_front"],
            "gt_align_iou_left": align_cfg["align_iou_left"],
            # Surface / card counts
            "gt_n_cards": gt_surf["n_cards"],
            "gt_cards_macro": gt_surf["n_cards_macro_ge40cm2"],
            "gt_cards_medium": gt_surf["n_cards_medium_10_40cm2"],
            "gt_cards_fine": gt_surf["n_cards_fine_lt10cm2"],
            "pr_n_cards": pr_surf["n_cards"],
            "pr_n_cards_noscalp": pr_noscalp_surf["n_cards"],
            "pr_cards_macro": pr_surf["n_cards_macro_ge40cm2"],
            "pr_cards_medium": pr_surf["n_cards_medium_10_40cm2"],
            "pr_cards_fine": pr_surf["n_cards_fine_lt10cm2"],
            "card_count_ratio_pr_over_gt": round(pr_surf["n_cards"] / max(gt_surf["n_cards"], 1), 3),
            # Surface area & layering
            "gt_n_tris": gt_surf["n_tris"],
            "pr_n_tris": pr_surf["n_tris"],
            "gt_area_cm2": gt_surf["total_area_cm2"],
            "pr_area_cm2": pr_surf["total_area_cm2"],
            "gt_layering_ratio": gt_surf["layering_ratio"],
            "pr_layering_ratio": pr_surf["layering_ratio"],
            "gt_top1_card_share_pct": gt_surf["top1_card_area_share_pct"],
            "pr_top1_card_share_pct": pr_surf["top1_card_area_share_pct"],
            "gt_med_card_aspect": gt_surf["median_card_aspect"],
            "pr_med_card_aspect": pr_surf["median_card_aspect"],
            "gt_sharp_edge_pct": gt_surf["sharp_edge_gt30deg_pct"],
            "pr_sharp_edge_pct": pr_surf["sharp_edge_gt30deg_pct"],
            # 3D geometry (world & crown-aligned)
            "world_cd_sym_mm": m3d_world["cd_sym_mm"],
            "world_fscore_10mm": m3d_world["fscore_10mm"],
            "al_cd_gt2pr_mm": m3d_aligned["cd_gt2pr_mm"],
            "al_cd_pr2gt_mm": m3d_aligned["cd_pr2gt_mm"],
            "al_cd_sym_mm": m3d_aligned["cd_sym_mm"],
            "al_hd95_mm": m3d_aligned["hd95_mm"],
            "al_fscore_5mm": m3d_aligned["fscore_5mm"],
            "al_fscore_10mm": m3d_aligned["fscore_10mm"],
            "al_normal_cos": m3d_aligned["normal_cos"],
            "al_normal_err_deg": m3d_aligned["normal_err_deg"],
            "noscalp_cd_sym_mm": m3d_noscalp["cd_sym_mm"],
            "front_bangs_cd_sym_mm": m3d_front["cd_sym_mm"],
            "front_bangs_f10": m3d_front["fscore_10mm"],
            # 2D head-removed features
            "hair_only_5view_iou": round(float(np.mean(list(ious_5.values()))), 3),
            "hair_only_front_iou": ious_5["front_0deg"],
            "front_half_hair_iou": bangs_audit["front_half_hair_iou"],
            "bangs_tip_corr_r": bangs_audit["bangs_tip_corr_r"],
            "bangs_tip_mae_px": bangs_audit["bangs_tip_mae_px"],
            "gt_depth_edge_dens_pct": round(100.0 * float(np.mean(edge_dens_gt)), 2),
            "pr_depth_edge_dens_pct": round(100.0 * float(np.mean(edge_dens_pr)), 2),
        }
        rows.append(row)
        audit_json["characters"][cid] = {
            "row": row,
            "pred_groups": pr_groups,
            "gt_card_areas_top30_cm2": gt_surf["card_areas_cm2"][:30],
            "pr_card_areas_top30_cm2": pr_surf["card_areas_cm2"][:30],
            "ious_5view": ious_5,
            "m3d_world": m3d_world,
            "m3d_aligned": m3d_aligned,
            "m3d_front": m3d_front,
        }

    # -----------------------------------------------------------------------
    # 6. Cross-Character Template Collapse Matrix (6x6 Chamfer Distance, mm)
    # -----------------------------------------------------------------------
    def pairwise_cd(dict_a: Dict[str, np.ndarray], dict_b: Dict[str, np.ndarray]) -> np.ndarray:
        M = np.zeros((len(CHARS), len(CHARS)), dtype=np.float64)
        trees_b = {c: cKDTree(dict_b[c]) for c in CHARS}
        trees_a = {c: cKDTree(dict_a[c]) for c in CHARS}
        for i, ca in enumerate(CHARS):
            for j, cb in enumerate(CHARS):
                d1, _ = trees_b[cb].query(dict_a[ca], k=1)
                d2, _ = trees_a[ca].query(dict_b[cb], k=1)
                M[i, j] = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) * 1000.0
        return M

    cd_gt_gt = pairwise_cd(gt_pts_aligned, gt_pts_aligned)
    cd_pr_pr = pairwise_cd(pr_pts_aligned, pr_pts_aligned)
    cd_pr_gt = pairwise_cd(pr_pts_aligned, gt_pts_aligned)

    off_diag = ~np.eye(len(CHARS), dtype=bool)
    gt_diversity_mm = float(np.mean(cd_gt_gt[off_diag]))
    pr_diversity_mm = float(np.mean(cd_pr_pr[off_diag]))
    diversity_ratio = pr_diversity_mm / max(gt_diversity_mm, 1e-6)
    rank1_hits = int(sum(int(np.argmin(cd_pr_gt[i])) == i for i in range(len(CHARS))))
    own_vs_other_gap_mm = float(np.mean(cd_pr_gt[off_diag]) - np.mean(np.diag(cd_pr_gt)))

    audit_json["cross_character_collapse"] = {
        "chars": CHARS,
        "gt_gt_cd_mm": np.round(cd_gt_gt, 2).tolist(),
        "pr_pr_cd_mm": np.round(cd_pr_pr, 2).tolist(),
        "pr_gt_cd_mm": np.round(cd_pr_gt, 2).tolist(),
        "gt_inter_diversity_mm": round(gt_diversity_mm, 2),
        "pr_inter_diversity_mm": round(pr_diversity_mm, 2),
        "diversity_ratio_pr_over_gt": round(diversity_ratio, 3),
        "rank1_identity_retrieval": f"{rank1_hits}/{len(CHARS)}",
        "own_vs_other_margin_mm": round(own_vs_other_gap_mm, 2),
    }

    # Save CSV and JSON
    csv_path = DATA_DIR / "hair_only_forensic_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (DATA_DIR / "hair_only_forensic_audit.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")

    # Print crisp verification summary to stdout
    print("=== HEAD-REMOVED HAIR-ONLY FORENSIC AUDIT (n=6 GT VRMs vs Unit 3 v2.2) ===")
    hdr = (
        f"{'Char':<17} | {'GT Cards(M/m/f)':<16} | {'Pr Cards(M/m/f)':<16} | "
        f"{'GT/Pr Top1%':<11} | {'CD_al(mm)':<9} | {'F1@10':<5} | {'NrmErr':<6} | {'Bangs r':<7} | {'DEdg GT/Pr%':<11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gt_c = f"{r['gt_n_cards']:3d}({r['gt_cards_macro']}/{r['gt_cards_medium']}/{r['gt_cards_fine']})"
        pr_c = f"{r['pr_n_cards']:3d}({r['pr_cards_macro']}/{r['pr_cards_medium']}/{r['pr_cards_fine']})"
        t1 = f"{r['gt_top1_card_share_pct']:4.1f}/{r['pr_top1_card_share_pct']:4.1f}"
        de = f"{r['gt_depth_edge_dens_pct']:4.1f}/{r['pr_depth_edge_dens_pct']:4.1f}"
        print(
            f"{r['character_id']:<17} | {gt_c:<16} | {pr_c:<16} | {t1:<11} | "
            f"{r['al_cd_sym_mm']:9.2f} | {r['al_fscore_10mm']:5.3f} | {r['al_normal_err_deg']:6.2f} | "
            f"{r['bangs_tip_corr_r']:7.3f} | {de:<11}"
        )
    print("\n=== AGGREGATE MEANS (n=6) ===")
    for k in [
        "gt_n_cards", "pr_n_cards", "pr_n_cards_noscalp", "gt_n_tris", "pr_n_tris",
        "gt_area_cm2", "pr_area_cm2", "gt_layering_ratio", "pr_layering_ratio",
        "gt_top1_card_share_pct", "pr_top1_card_share_pct",
        "gt_sharp_edge_pct", "pr_sharp_edge_pct",
        "world_cd_sym_mm", "al_cd_sym_mm", "al_hd95_mm", "al_fscore_5mm", "al_fscore_10mm",
        "al_normal_cos", "al_normal_err_deg", "front_bangs_cd_sym_mm",
        "hair_only_5view_iou", "front_half_hair_iou", "bangs_tip_corr_r",
        "gt_depth_edge_dens_pct", "pr_depth_edge_dens_pct",
    ]:
        vals = [r[k] for r in rows]
        print(f"  {k:<26}: mean={np.mean(vals):.3f}, sd={np.std(vals):.3f}, min={np.min(vals):.3f}, max={np.max(vals):.3f}")
    print("\n=== CROSS-CHARACTER TEMPLATE COLLAPSE AUDIT ===")
    print(json.dumps(audit_json["cross_character_collapse"], indent=2))

    # -----------------------------------------------------------------------
    # 7. Figure 1: Head-Removed Hair-Only Card-Colored Comparison Gallery
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(len(CHARS), 8, figsize=(18.5, 14.5), dpi=180)
    col_titles = [
        "GT Front (Cards)", "Pred Front (Cards)",
        "GT Left (Cards)", "Pred Left (Cards)",
        "GT Back (Cards)", "Pred Back (Cards)",
        "GT Oblique (Cards)", "Pred Oblique (Cards)",
    ]
    v_order = ["front_0deg", "left_90deg", "back_180deg", "oblique_30deg"]
    for ci, (cid, r) in enumerate(zip(CHARS, rows)):
        for vi, vn in enumerate(v_order):
            ax_g = axes[ci, 2 * vi]
            ax_p = axes[ci, 2 * vi + 1]
            ax_g.imshow(gallery_imgs[cid][f"gt_{vn}"])
            ax_p.imshow(gallery_imgs[cid][f"pr_{vn}"])
            for ax in (ax_g, ax_p):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#CCCCCC")
                    sp.set_linewidth(0.8)
            if ci == 0:
                ax_g.set_title(col_titles[2 * vi], fontsize=9.5, fontweight="bold", pad=6)
                ax_p.set_title(col_titles[2 * vi + 1], fontsize=9.5, fontweight="bold", color="#991B1B", pad=6)
        axes[ci, 0].set_ylabel(
            f"{cid}\nGT:{r['gt_n_cards']} cards\nPred:{r['pr_n_cards']} cards\nCD:{r['al_cd_sym_mm']:.1f}mm",
            fontsize=8.5, fontweight="bold", rotation=90, labelpad=6,
        )
    fig.suptitle("Head-Removed Hair-Only Surface & Card Audit (Colored by Connected Card ID)", fontsize=13.5, fontweight="bold", y=0.992)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.978])
    fig.savefig(ASSETS_DIR / "hair_only_surface_forensic_audit.png", dpi=180)
    fig.savefig(ASSETS_DIR / "hair_only_surface_forensic_audit.svg")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 8. Figure 2: 4-Panel Quantitative Surface & Template Collapse Diagnostics
    # -----------------------------------------------------------------------
    fig2, axarr = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180)
    short_names = [c.replace("Anima_", "A_").replace("_VRM1", "").replace("Sharp_", "") for c in CHARS]
    x = np.arange(len(CHARS))
    w = 0.36

    # Panel A: Connected Hair-Card Count (GT vs Pred)
    ax = axarr[0, 0]
    gt_m = [r["gt_cards_macro"] for r in rows]
    gt_d = [r["gt_cards_medium"] for r in rows]
    gt_f = [r["gt_cards_fine"] for r in rows]
    pr_m = [r["pr_cards_macro"] for r in rows]
    pr_d = [r["pr_cards_medium"] for r in rows]
    pr_f = [r["pr_cards_fine"] for r in rows]
    ax.bar(x - w / 2, gt_m, w, label="GT Macro (>=40 cm²)", color="#1D4ED8")
    ax.bar(x - w / 2, gt_d, w, bottom=gt_m, label="GT Medium (10-40 cm²)", color="#60A5FA")
    ax.bar(x - w / 2, gt_f, w, bottom=np.add(gt_m, gt_d), label="GT Fine (<10 cm²)", color="#BFDBFE")
    ax.bar(x + w / 2, pr_m, w, label="Pred Macro (>=40 cm²)", color="#B91C1C")
    ax.bar(x + w / 2, pr_d, w, bottom=pr_m, label="Pred Medium (10-40 cm²)", color="#F87171")
    ax.bar(x + w / 2, pr_f, w, bottom=np.add(pr_m, pr_d), label="Pred Fine (<10 cm²)", color="#FECACA")
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r["gt_n_cards"] + 2.0, str(r["gt_n_cards"]), ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E3A8A")
        ax.text(i + w / 2, r["pr_n_cards"] + 2.0, str(r["pr_n_cards"]), ha="center", va="bottom", fontsize=8, fontweight="bold", color="#991B1B")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Connected Hair-Card Count (count)")
    ax.set_ylim(0, max(r["gt_n_cards"] for r in rows) * 1.18)
    ax.set_title("A. Connected Hair-Card Count (GT vs Pred v2.2)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 3D Surface Geometry Error (Head-Removed, Crown-Aligned)
    ax = axarr[0, 1]
    cd_al = [r["al_cd_sym_mm"] for r in rows]
    cd_fb = [r["front_bangs_cd_sym_mm"] for r in rows]
    f10 = [r["al_fscore_10mm"] for r in rows]
    b1 = ax.bar(x - w / 2, cd_al, w, label="Full Hair CD (mm)", color="#7C3AED")
    b2 = ax.bar(x + w / 2, cd_fb, w, label="Front Bangs CD (mm)", color="#EA580C")
    ax.axhline(5.0, color="#15803D", linestyle="--", linewidth=1.2, label="Production Target (<=5 mm)")
    ax2 = ax.twinx()
    ax2.plot(x, f10, "ko-", linewidth=1.8, markersize=6, label="F-Score @ 10 mm")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("F-Score @ 10 mm (0-1)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Symmetric Chamfer Distance (mm)")
    ax.set_ylim(0, max(max(cd_al), max(cd_fb)) * 1.25)
    ax.set_title("B. Head-Removed 3D Chamfer Distance & F-Score", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Monolithic Helmet Dominance & Bangs Feature Alignment
    ax = axarr[1, 0]
    gt_t1 = [r["gt_top1_card_share_pct"] for r in rows]
    pr_t1 = [r["pr_top1_card_share_pct"] for r in rows]
    bangs_r = [r["bangs_tip_corr_r"] for r in rows]
    ax.bar(x - w / 2, gt_t1, w, label="GT Largest-Card Area Share (%)", color="#0F766E")
    ax.bar(x + w / 2, pr_t1, w, label="Pred Largest-Card Area Share (%)", color="#DC2626")
    ax3 = ax.twinx()
    ax3.plot(x, bangs_r, "s--", color="#1D4ED8", linewidth=1.8, markersize=6, label="Bangs Tip Profile Corr r")
    ax3.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax3.set_ylim(-0.6, 1.05)
    ax3.set_ylabel("Front Bangs Tip Correlation r")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Top-1 Surface Area Share (%)")
    ax.set_ylim(0, 75)
    ax.set_title("C. Helmet Dominance vs Bangs Silhouette Correlation", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Pred-to-GT 6x6 Chamfer Retrieval Matrix (Template Collapse Check)
    ax = axarr[1, 1]
    im = ax.imshow(cd_pr_gt, cmap="viridis_r", aspect="auto")
    cbar = fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("3D Chamfer Distance (mm)")
    ax.set_xticks(range(len(CHARS)))
    ax.set_yticks(range(len(CHARS)))
    ax.set_xticklabels(short_names, fontsize=8, rotation=25, ha="right")
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("GT Target Hair")
    ax.set_ylabel("Pred v2.2 Hair")
    ax.set_title(f"D. Pred-vs-GT 3D CD Matrix (Rank-1: {rank1_hits}/6, DivRatio: {diversity_ratio:.2f})", fontsize=10.5, fontweight="bold")
    for i in range(len(CHARS)):
        best_j = int(np.argmin(cd_pr_gt[i]))
        for j in range(len(CHARS)):
            txt = f"{cd_pr_gt[i, j]:.1f}"
            fw = "bold" if j == best_j else "normal"
            col = "white" if cd_pr_gt[i, j] > np.median(cd_pr_gt) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, fontweight=fw, color=col)
            if j == best_j:
                rect_col = "#22C55E" if j == i else "#EF4444"
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=rect_col, linewidth=2.0))

    fig2.suptitle("Head-Removed Hair-Only Quantitative Forensic Diagnostics (n=6)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    fig2.savefig(ASSETS_DIR / "hair_only_quantitative_diagnostics.png", dpi=180)
    fig2.savefig(ASSETS_DIR / "hair_only_quantitative_diagnostics.svg")
    plt.close(fig2)
    print("\nSaved forensic CSV, JSON, and 2 PNG+SVG figures successfully.")


if __name__ == "__main__":
    main()
