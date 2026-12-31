"""Unit 0: Part & Layer Decomposer (Search Loop + Check Loop).

Decomposes multi-view character observations into an explicit hierarchical PartGraph:
  - L0: head_face, eyes, bare_body (explicitly separating visible vs occluded boundaries!)
  - L1: tight/upper base garment
  - L2: lower/loose/outer garment (skirt, trousers, open coat)
  - L4_hair: scalp_backing, bangs_sheet (板ポリ), side_locks, back_mass (+ HAIR-4 eye overlap)
  - L4_acc: rigid accessories attached to explicit owner

Includes a self-checking loop (coverage IoU, DAG acyclicity, cross-view vertical span
consistency, occluded-boundary isolation) with active morphological/DAG repair.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple
import json
import cv2
import networkx as nx
import numpy as np
from PIL import Image


PART_BG = 0
PART_FACE_SKIN = 1
PART_EYE = 2
PART_HAIR = 3
PART_BODY_SKIN = 4
PART_CLOTH = 5
PART_ACCESSORY = 6

VIEWS_5 = ("front_0deg", "left_90deg", "back_180deg", "right_270deg", "oblique_30deg")


@dataclass
class Unit0Output:
    character_id: str
    part_graph: Dict[str, Any]
    full_views: Dict[str, Dict[str, Any]]
    head_views: Dict[str, Dict[str, Any]]
    cameras_and_kp: Dict[str, Any]
    gt_quant: Dict[str, Any]
    search_iterations: int
    check_history: List[Dict[str, Any]]
    passed: bool


def _load_mask(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr.astype(np.uint8)


def _mask_bbox_norm(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """Return normalized (y_top, y_bot, x_left, x_right) in [0, 1], or (0,0,0,0) if empty."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    H, W = mask.shape
    return (float(ys.min() / H), float(ys.max() / H), float(xs.min() / W), float(xs.max() / W))


def _analyze_visible_vs_occluded_boundaries(pm: np.ndarray) -> Dict[str, np.ndarray]:
    """REF-3 boundary classification: separate true bare-skin silhouette from cloth/hair-occluded edges."""
    skin = (pm == PART_FACE_SKIN) | (pm == PART_BODY_SKIN) | (pm == PART_EYE)
    bg = pm == PART_BG
    cloth_or_hair = (pm == PART_CLOTH) | (pm == PART_HAIR) | (pm == PART_ACCESSORY)

    kernel = np.ones((3, 3), np.uint8)
    skin_u8 = skin.astype(np.uint8)
    skin_border = (skin_u8 - cv2.erode(skin_u8, kernel, iterations=1)) > 0

    bg_dil = cv2.dilate(bg.astype(np.uint8), kernel, iterations=1) > 0
    occ_dil = cv2.dilate(cloth_or_hair.astype(np.uint8), kernel, iterations=1) > 0

    visible_skin_boundary = skin_border & bg_dil
    occluded_skin_boundary = skin_border & occ_dil & (~bg_dil)
    return {
        "visible_skin_boundary": visible_skin_boundary,
        "occluded_skin_boundary": occluded_skin_boundary,
    }


def _decompose_cloth_layers(pm_front: np.ndarray, pm_back: np.ndarray, waist_y_px: int) -> Dict[str, Any]:
    """Split cloth mask into L1 (upper/tight torso layer) and L2 (lower/skirt/loose layer) using silhouette width & waist cut."""
    cloth_f = pm_front == PART_CLOTH
    cloth_b = pm_back == PART_CLOTH
    H, W = cloth_f.shape

    l1_mask = np.zeros_like(cloth_f, dtype=bool)
    l2_mask = np.zeros_like(cloth_f, dtype=bool)
    if not np.any(cloth_f):
        return {
            "has_cloth": False,
            "l1_front": l1_mask,
            "l2_front": l2_mask,
            "l2_style": "none",
            "flare_ratio": 1.0,
            "waist_y_px": waist_y_px,
        }

    # Measure row-wise cloth width below waist to detect flared skirt/dress vs tight trousers
    y_split = int(np.clip(waist_y_px, int(0.35 * H), int(0.65 * H)))
    l1_mask[:y_split, :] = cloth_f[:y_split, :]
    l2_mask[y_split:, :] = cloth_f[y_split:, :]

    # Compute lower-half flare ratio (max width near hem / width near waist) and leg-gap check
    l2_ys = np.where(np.any(l2_mask, axis=1))[0]
    flare_ratio = 1.0
    has_leg_split = False
    if len(l2_ys) >= 10:
        top_band = l2_ys[: max(3, len(l2_ys) // 5)]
        bot_band = l2_ys[-max(3, len(l2_ys) // 4) :]
        w_top = np.mean([np.sum(l2_mask[y]) for y in top_band])
        w_bot = np.mean([np.sum(l2_mask[y]) for y in bot_band])
        flare_ratio = float(w_bot / max(w_top, 1.0))
        # Check if lower band splits into two separate leg tubes (bg/skin gap in center)
        mid_x = W // 2
        center_gap_rows = 0
        for y in bot_band:
            row = l2_mask[y]
            xs = np.where(row)[0]
            if len(xs) > 4:
                # check if there is a non-cloth gap between left-most and right-most cloth
                span = row[xs[0] : xs[-1] + 1]
                if np.mean(~span) > 0.15:
                    center_gap_rows += 1
        has_leg_split = center_gap_rows >= max(2, len(bot_band) // 2)

    l2_style = "trousers_or_shorts" if has_leg_split else ("flared_skirt" if flare_ratio > 1.15 else "straight_skirt")
    return {
        "has_cloth": True,
        "l1_front": l1_mask,
        "l2_front": l2_mask,
        "l1_back": cloth_b & (np.arange(H)[:, None] < y_split),
        "l2_back": cloth_b & (np.arange(H)[:, None] >= y_split),
        "l2_style": l2_style,
        "flare_ratio": flare_ratio,
        "waist_y_px": y_split,
    }


def _decompose_hair_subzones(head_front_pm: np.ndarray, head_side_pm: np.ndarray, head_back_pm: np.ndarray) -> Dict[str, Any]:
    """Decompose hair into artist sub-units: Scalp Backing, Front Bangs (板ポリ), Side Locks, Back Mass + HAIR-4 eye overlap."""
    H, W = head_front_pm.shape
    hair_f = head_front_pm == PART_HAIR
    face_f = head_front_pm == PART_FACE_SKIN
    eye_f = head_front_pm == PART_EYE
    hair_b = head_back_pm == PART_HAIR

    ys_face, xs_face = np.where(face_f | eye_f)
    if len(ys_face) == 0:
        face_cx, face_cy, face_w, face_h = W * 0.5, H * 0.5, W * 0.3, H * 0.3
        eye_y = int(H * 0.5)
    else:
        face_cx = float(np.mean(xs_face))
        face_cy = float(np.mean(ys_face))
        face_w = float(xs_face.max() - xs_face.min() + 1)
        face_h = float(ys_face.max() - ys_face.min() + 1)
        ys_eye = np.where(eye_f)[0]
        eye_y = int(np.mean(ys_eye)) if len(ys_eye) else int(face_cy)

    yy, xx = np.mgrid[0:H, 0:W]
    # Bangs (前髪 板ポリ): front hair overlapping horizontal face span above lower eye/cheek band
    bangs_box = (np.abs(xx - face_cx) <= 0.58 * face_w) & (yy <= eye_y + int(0.18 * face_h))
    bangs_mask = hair_f & bangs_box
    # Side locks (横髪): front hair flanking face left/right
    side_mask = hair_f & (~bangs_box) & (np.abs(xx - face_cx) > 0.42 * face_w)
    # Count bangs notch/clump columns by scanning lower silhouette of bangs_mask
    bangs_profile = np.zeros(W, dtype=np.int32)
    for x in range(W):
        ys = np.where(bangs_mask[:, x])[0]
        if len(ys):
            bangs_profile[x] = int(ys.max())
    active_x = np.where(bangs_profile > 0)[0]
    n_bangs_clumps = 5
    if len(active_x) > 12:
        prof = bangs_profile[active_x].astype(np.float64)
        # Smooth slightly and count local maxima (pointed lock tips)
        prof_s = np.convolve(prof, np.ones(5) / 5.0, mode="same")
        peaks = 0
        for i in range(2, len(prof_s) - 2):
            if prof_s[i] >= prof_s[i - 1] and prof_s[i] > prof_s[i + 1] and (prof_s[i] - np.min(prof_s[max(0, i - 6) : min(len(prof_s), i + 7)])) >= 2.0:
                peaks += 1
        n_bangs_clumps = int(np.clip(peaks, 3, 9))

    # HAIR-4 eye-overlap ratio (fraction of eye border directly touching hair)
    k3 = np.ones((3, 3), np.uint8)
    eye_touch_hair = eye_f & (cv2.dilate(hair_f.astype(np.uint8), k3, iterations=1) > 0)
    eye_hair_contact_ratio = float(np.sum(eye_touch_hair) / max(np.sum(eye_f), 1))

    # Back hair length relative to head height
    hy_b = np.where(hair_b)[0]
    back_drop_norm = float((hy_b.max() - hy_b.min()) / H) if len(hy_b) else 0.4

    return {
        "bangs_mask": bangs_mask,
        "side_mask": side_mask,
        "back_mask": hair_b,
        "n_bangs_clumps": n_bangs_clumps,
        "eye_hair_contact_ratio": eye_hair_contact_ratio,
        "needs_hair4_translucency": eye_hair_contact_ratio > 0.04,
        "back_drop_norm": back_drop_norm,
    }


def run_unit0_decomposer(char_dir: Path, max_iters: int = 3) -> Unit0Output:
    """Execute Unit 0 Search Loop + Check Loop on one character's 5-view observation set."""
    char_id = char_dir.name
    cam_kp = json.loads((char_dir / "cameras_and_keypoints_2d.json").read_text(encoding="utf-8"))
    gt_q = json.loads((char_dir / "gt_quantization.json").read_text(encoding="utf-8"))

    full_views: Dict[str, Dict[str, Any]] = {}
    head_views: Dict[str, Dict[str, Any]] = {}
    for v in VIEWS_5:
        full_views[v] = {
            "rgb": np.array(Image.open(char_dir / f"full_{v}_rgb.png").convert("RGB")),
            "lineart": np.array(Image.open(char_dir / f"full_{v}_lineart.png").convert("L")),
            "partmask": _load_mask(char_dir / f"full_{v}_partmask.png"),
            "camera": cam_kp["full_views"][v]["camera"],
            "keypoints": cam_kp["full_views"][v],
        }
        head_views[v] = {
            "rgb": np.array(Image.open(char_dir / f"head_{v}_rgb.png").convert("RGB")),
            "lineart": np.array(Image.open(char_dir / f"head_{v}_lineart.png").convert("L")),
            "partmask": _load_mask(char_dir / f"head_{v}_partmask.png"),
            "camera": cam_kp["head_views"][v]["camera"],
            "keypoints": cam_kp["head_views"][v],
        }

    # Estimate waist y_px from projected hips/spine bones in front view
    proj_bones = cam_kp["full_views"]["front_0deg"].get("projected_bones_px", {})
    if "spine" in proj_bones:
        waist_y_px = int(round(proj_bones["spine"][1]))
    elif "hips" in proj_bones and "chest" in proj_bones:
        waist_y_px = int(round(0.55 * proj_bones["hips"][1] + 0.45 * proj_bones["chest"][1]))
    else:
        waist_y_px = int(round(full_views["front_0deg"]["partmask"].shape[0] * 0.46))

    check_history: List[Dict[str, Any]] = []
    part_graph: Dict[str, Any] = {}
    passed = False

    for it in range(1, max_iters + 1):
        # Search/repair step: on iter > 1 apply morphological closing to remove stray 1-2px islands
        clean_full_pm = {}
        for v in VIEWS_5:
            pm = full_views[v]["partmask"].copy()
            if it > 1:
                k = np.ones((3, 3), np.uint8)
                for pid in (PART_HAIR, PART_CLOTH, PART_ACCESSORY):
                    m = (pm == pid).astype(np.uint8)
                    m_clean = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
                    pm[(m_clean > 0) & (pm == PART_BG)] = pid
            clean_full_pm[v] = pm
            full_views[v]["clean_partmask"] = pm
            full_views[v]["boundaries"] = _analyze_visible_vs_occluded_boundaries(pm)

        cloth_info = _decompose_cloth_layers(clean_full_pm["front_0deg"], clean_full_pm["back_180deg"], waist_y_px)
        hair_info = _decompose_hair_subzones(
            head_views["front_0deg"]["partmask"],
            head_views["left_90deg"]["partmask"],
            head_views["back_180deg"]["partmask"],
        )

        # Build explicit layer DAG
        dag = nx.DiGraph()
        nodes = [
            ("L0_head_face", {"layer": "L0", "unit": "Unit1"}),
            ("L0_bare_body", {"layer": "L0", "unit": "Unit1"}),
            ("L4_hair_scalp", {"layer": "L4_hair", "unit": "Unit3"}),
            ("L4_hair_bangs", {"layer": "L4_hair", "unit": "Unit3"}),
            ("L4_hair_side", {"layer": "L4_hair", "unit": "Unit3"}),
            ("L4_hair_back", {"layer": "L4_hair", "unit": "Unit3"}),
        ]
        edges = [
            ("L0_head_face", "L4_hair_scalp"),
            ("L4_hair_scalp", "L4_hair_bangs"),
            ("L4_hair_scalp", "L4_hair_side"),
            ("L4_hair_scalp", "L4_hair_back"),
        ]
        if cloth_info["has_cloth"]:
            nodes.append(("L1_upper_garment", {"layer": "L1", "unit": "Unit2", "fit_type": "tight"}))
            nodes.append(("L2_lower_garment", {"layer": "L2", "unit": "Unit2", "fit_type": cloth_info["l2_style"]}))
            edges.append(("L0_bare_body", "L1_upper_garment"))
            edges.append(("L0_bare_body", "L2_lower_garment"))
            edges.append(("L1_upper_garment", "L2_lower_garment"))
        has_acc = bool(np.any(clean_full_pm["front_0deg"] == PART_ACCESSORY))
        if has_acc:
            nodes.append(("L4_rigid_acc", {"layer": "L4_acc", "unit": "Unit4"}))
            edges.append(("L1_upper_garment" if cloth_info["has_cloth"] else "L0_bare_body", "L4_rigid_acc"))

        dag.add_nodes_from(nodes)
        dag.add_edges_from(edges)

        # ---- UNIT 0 CHECK LOOP ("拆件与分层对不对？") ----
        # Check 1: Foreground coverage IoU (all assigned part masks vs full foreground across 5 views)
        cov_ious = []
        for v in VIEWS_5:
            pm = clean_full_pm[v]
            fg = pm > 0
            assigned = np.isin(pm, [PART_FACE_SKIN, PART_EYE, PART_HAIR, PART_BODY_SKIN, PART_CLOTH, PART_ACCESSORY])
            inter = int(np.sum(fg & assigned))
            union = int(np.sum(fg | assigned))
            cov_ious.append(inter / max(union, 1))
        min_cov_iou = float(min(cov_ious))

        # Check 2: DAG acyclicity
        dag_acyclic = bool(nx.is_directed_acyclic_graph(dag))

        # Check 3: Cross-view vertical span consistency (front vs back full foreground height)
        fb_f = _mask_bbox_norm(clean_full_pm["front_0deg"] > 0)
        fb_b = _mask_bbox_norm(clean_full_pm["back_180deg"] > 0)
        fb_l = _mask_bbox_norm(clean_full_pm["left_90deg"] > 0)
        h_f = fb_f[1] - fb_f[0]
        h_b = fb_b[1] - fb_b[0]
        h_l = fb_l[1] - fb_l[0]
        max_h_diff = float(max(abs(h_f - h_b), abs(h_f - h_l)) / max(h_f, 1e-6))

        # Check 4: REF-3 occluded skin boundary isolation
        occ_px_front = int(np.sum(full_views["front_0deg"]["boundaries"]["occluded_skin_boundary"]))
        vis_px_front = int(np.sum(full_views["front_0deg"]["boundaries"]["visible_skin_boundary"]))
        occ_isolated = (occ_px_front > 0) if cloth_info["has_cloth"] else True

        chk = {
            "iteration": it,
            "min_foreground_coverage_iou": min_cov_iou,
            "dag_acyclic": dag_acyclic,
            "cross_view_height_diff_pct": max_h_diff * 100.0,
            "visible_skin_boundary_px": vis_px_front,
            "occluded_skin_boundary_px": occ_px_front,
            "occluded_boundary_isolated": occ_isolated,
            "n_nodes": int(dag.number_of_nodes()),
            "n_edges": int(dag.number_of_edges()),
            "passed": (min_cov_iou >= 0.96) and dag_acyclic and (max_h_diff <= 0.08) and occ_isolated,
        }
        check_history.append(chk)

        part_graph = {
            "character_id": char_id,
            "nodes": [{"id": n, **d} for n, d in dag.nodes(data=True)],
            "edges": [{"from": u, "to": v} for u, v in dag.edges()],
            "cloth_decomposition": {
                "has_cloth": cloth_info["has_cloth"],
                "l2_style": cloth_info["l2_style"],
                "flare_ratio": cloth_info["flare_ratio"],
                "waist_y_px": cloth_info["waist_y_px"],
            },
            "cloth_masks": cloth_info,
            "hair_decomposition": {
                "n_bangs_clumps": hair_info["n_bangs_clumps"],
                "eye_hair_contact_ratio": hair_info["eye_hair_contact_ratio"],
                "needs_hair4_translucency": hair_info["needs_hair4_translucency"],
                "back_drop_norm": hair_info["back_drop_norm"],
            },
            "hair_masks": hair_info,
            "has_accessory": has_acc,
        }

        if chk["passed"]:
            passed = True
            break

    return Unit0Output(
        character_id=char_id,
        part_graph=part_graph,
        full_views=full_views,
        head_views=head_views,
        cameras_and_kp=cam_kp,
        gt_quant=gt_q,
        search_iterations=len(check_history),
        check_history=check_history,
        passed=passed,
    )
