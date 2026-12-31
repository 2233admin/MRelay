#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCard-RLVR-Env v1: Decoupled Local Open-Source VLM Policy + 3D RLVR Trial-and-Error Env.

Implements the Env RSI / Data RSI closed-loop architecture for head-removed anime hair:
  1. HairCardRLVREnv:
     - reset(cid): loads strictly 2D multi-view observations (RGB + lineart + partmask + skull)
       with ZERO 3D GT hair leakage.
     - step(action_json): updates HairStyleParams, synthesizes multi-scale HairCardSet,
       runs Anti-Reward-Hacking Inference Verifier, renders Red/Blue visual error maps,
       and returns (obs_summary, reward, done, info).
     - verify_inference(): anti-hacking gates (5-view silhouette, front bangs tip corr r,
       2D Gabor orientation alignment, max top-1 card area share <= 18%, multi-scale
       Macro/Medium/Fine card counts, skull clearance, clean manifold topology).
  2. Decoupled Policy Interface (HairPolicyBase):
     - LocalOpenVLMClientPolicy: OpenAI-compatible local uncensored VLM adapter
       (vLLM / Ollama / SGLang / llama.cpp; e.g., Qwen2.5-VL-7B-Instruct).
     - DeterministicVisualFeedbackPolicy: closed-loop visual-error RLVR search policy
       generating verified (state, action, reward, error_report) trajectories for Data RSI.
  3. Apples-to-Apples Head-Removed GT Forensic Benchmark (HairCard-RLVR v1 vs Unit 3 v2.2):
     - Evaluates all 6 GT VRM characters with the exact metrics from hair_surface_forensic_audit.py,
       persists CSV/JSON/JSONL trajectories + RSI Quadrant Telemetry, and renders visual proof.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path("/home/sandbox/workspace/mrelay_research")
DS_DIR = ROOT / "data" / "anime3d_gt_dataset"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
OUT_MESH_DIR = ASSETS_DIR / "hair_rlvr_v1_meshes"

sys.path.insert(0, str(ROOT))
from unit_pipeline.geom_core import (  # noqa: E402
    MeshPart,
    check_mesh_topology_and_winding,
    compute_mask_iou,
    compute_vertex_normals,
    rasterize_parts,
)
from unit_pipeline.hair_card_engine import (  # noqa: E402
    HairCardRecord,
    HairStyleParams,
    combine_hair_parts,
    compute_2d_orientation_field,
    load_2d_hair_observation,
    synthesize_hair_card_set,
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
from unit_pipeline.unit0_decomposer import (  # noqa: E402
    PART_BODY_SKIN,
    PART_CLOTH,
    PART_EYE,
    PART_FACE_SKIN,
    PART_HAIR,
    VIEWS_5,
)


# ---------------------------------------------------------------------------
# 1. Anti-Reward-Hacking Inference Verifier (ZERO 3D GT Leakage!)
# ---------------------------------------------------------------------------
def _compute_front_bangs_inference_metrics(
    parts: List[MeshPart],
    obs: Dict[str, Any],
) -> Dict[str, float]:
    """Compare predicted front-half hair against strictly 2D front bangs observation."""
    hc = obs["head_center"]
    cam_f = obs["head_obs"]["front_0deg"]["camera"]
    bangs_obs = obs["bangs_obs"]
    obs_hair = obs["head_obs"]["front_0deg"]["hair_mask"]
    obs_face = (obs["head_obs"]["front_0deg"]["partmask"] == PART_FACE_SKIN) | (
        obs["head_obs"]["front_0deg"]["partmask"] == PART_EYE
    )

    # Keep only front-half faces (y < hc_y + 0.015) so back hair does not hide bangs cutout!
    V_all, F_all, cids_all = combine_hair_parts(parts)
    fc = V_all[F_all].mean(axis=1)
    keep = fc[:, 1] < hc[1] + 0.015
    if not np.any(keep):
        return {
            "front_bangs_iou": 0.0,
            "obs_bangs_tip_corr_r": 0.0,
            "obs_bangs_tip_mae_px": 99.0,
            "obs_bangs_tip_bias_px": 0.0,
        }
    sf = F_all[keep]
    u, inv = np.unique(sf, return_inverse=True)
    front_part = MeshPart(
        name="pred_front_half",
        layer="L4_hair",
        part_id=PART_HAIR,
        vertices=V_all[u],
        faces=inv.reshape(-1, 3).astype(np.int32),
        normals=compute_vertex_normals(V_all[u], inv.reshape(-1, 3).astype(np.int32)),
        region_ids=cids_all[keep],
        color_rgb=(120, 120, 120),
    )
    pr_front = rasterize_parts([front_part], cam_f, use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR

    # Compare predicted bangs region against observed bangs_mask
    obs_bangs_m = bangs_obs["bangs_mask"]
    # Restrict predicted mask to same x-span & above chin so side locks below chin don't distort bangs IoU
    H, W = obs_hair.shape
    v_tip_obs = bangs_obs["v_tip_px"]
    valid_cols = np.where(np.isfinite(v_tip_obs))[0]
    if len(valid_cols) < 12:
        return {
            "front_bangs_iou": float(compute_mask_iou(pr_front, obs_hair)),
            "obs_bangs_tip_corr_r": 0.0,
            "obs_bangs_tip_mae_px": 99.0,
            "obs_bangs_tip_bias_px": 0.0,
        }

    # Restrict to forehead face width (middle 72% of valid_cols)
    c0 = int(valid_cols[0] + 0.14 * (valid_cols[-1] - valid_cols[0]))
    c1 = int(valid_cols[-1] - 0.14 * (valid_cols[-1] - valid_cols[0]))
    ys_obs_l, ys_pr_l = [], []
    for x in range(c0, c1 + 1):
        if not np.isfinite(v_tip_obs[x]):
            continue
        yp = np.where(pr_front[:, x])[0]
        if len(yp) == 0:
            continue
        last = int(yp[0])
        for yv in yp[1:]:
            if int(yv) - last <= 4:
                last = int(yv)
            else:
                break
        ys_obs_l.append(float(v_tip_obs[x]))
        ys_pr_l.append(float(last))

    # Bangs mask IoU inside forehead columns
    col_mask = np.zeros((H, W), dtype=bool)
    col_mask[:, c0 : c1 + 1] = True
    # Exclude face pixels below forehead? Compare directly against obs_bangs_m inside col_mask
    pr_bangs_box = pr_front & col_mask & (~obs_face | pr_front)
    # Better: crop to rows above max(obs_bangs_m) + 18 px
    yb = np.where(obs_bangs_m)[0]
    y_cut = int(yb.max()) + 18 if len(yb) else int(H * 0.65)
    row_mask = np.arange(H)[:, None] <= y_cut
    bangs_iou = compute_mask_iou(pr_front & col_mask & row_mask, obs_bangs_m & col_mask & row_mask)

    if len(ys_obs_l) < 8:
        return {
            "front_bangs_iou": round(bangs_iou, 3),
            "obs_bangs_tip_corr_r": 0.0,
            "obs_bangs_tip_mae_px": 99.0,
            "obs_bangs_tip_bias_px": 0.0,
        }
    yo = np.asarray(ys_obs_l)
    yp_a = np.asarray(ys_pr_l)
    if np.std(yo) < 1e-5 or np.std(yp_a) < 1e-5:
        r_val = 0.0
    else:
        r_val = float(np.corrcoef(yo, yp_a)[0, 1])
    mae = float(np.mean(np.abs(yp_a - yo)))
    # Positive bias_px means predicted bangs hang LOWER (larger pixel y) than observed -> need positive z_offset!
    bias = float(np.mean(yp_a - yo))
    return {
        "front_bangs_iou": round(bangs_iou, 3),
        "obs_bangs_tip_corr_r": round(r_val, 3),
        "obs_bangs_tip_mae_px": round(mae, 2),
        "obs_bangs_tip_bias_px": round(bias, 2),
    }


def _compute_2d_orientation_alignment(
    parts: List[MeshPart],
    obs: Dict[str, Any],
) -> float:
    """Measure 2D hair-flow orientation error (deg) between rendered card shading/edges and input Gabor field."""
    errs = []
    for vname in ("front_0deg", "left_90deg", "back_180deg"):
        vobs = obs["head_obs"][vname]
        cam = vobs["camera"]
        out = rasterize_parts(parts, cam, render_rgb=True, use_region_ids=False)
        rgb_pr = out["rgb"]
        mask_pr = out["id_map"] == PART_HAIR
        mask_obs = vobs["hair_mask"]
        both = mask_pr & mask_obs
        if np.sum(both) < 60:
            continue
        # Extract edges of rendered hair cards (card boundaries + ridges)
        gray_pr = cv2.cvtColor(rgb_pr, cv2.COLOR_RGB2GRAY)
        edges_pr = 255 - cv2.Canny(gray_pr, 30, 90)
        or_pr = compute_2d_orientation_field(rgb_pr, edges_pr, mask_pr)
        or_gt = vobs["orient"]
        # Weight by pixels where BOTH input and prediction have coherent hair-strand orientation
        w = or_gt["coherence"] * or_pr["coherence"] * both.astype(np.float32)
        strong = w > 0.08
        if np.sum(strong) < 25:
            continue
        da = np.abs(or_pr["tangent_rad"][strong] - or_gt["tangent_rad"][strong])
        da = np.minimum(da, math.pi - da)  # orientation is mod pi
        w_s = w[strong]
        errs.append(float(np.degrees(np.sum(da * w_s) / max(float(np.sum(w_s)), 1e-6))))
    return round(float(np.mean(errs)), 2) if errs else 45.0


def _compute_skull_clearance(V: np.ndarray, obs: Dict[str, Any]) -> Dict[str, float]:
    """Check hair vertex penetration inside the inner skull safety ellipsoid."""
    hc = obs["head_center"]
    rx, ry, rz = obs["skull_radii"]
    # Inner skull safety surface is 0.90 of outer skull ellipsoid (skin/scalp margin)
    nx = (V[:, 0] - hc[0]) / max(rx * 0.90, 1e-4)
    ny = (V[:, 1] - hc[1]) / max(ry * 0.90, 1e-4)
    nz = (V[:, 2] - hc[2]) / max(rz * 0.90, 1e-4)
    ell = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    # Approximate radial clearance in mm
    mean_r = float((rx + ry + rz) / 3.0)
    clear_mm = (ell - 1.0) * mean_r * 1000.0
    n_pen = int(np.sum(clear_mm < 0.0))
    return {
        "min_skull_clear_mm": round(float(np.min(clear_mm)), 2),
        "p01_skull_clear_mm": round(float(np.percentile(clear_mm, 1.0)), 2),
        "pen_vert_pct": round(100.0 * n_pen / max(len(V), 1), 2),
    }


def verify_hair_inference(
    parts: List[MeshPart],
    obs: Dict[str, Any],
) -> Dict[str, Any]:
    """Strict Anti-Reward-Hacking Inference Verifier (runs on ANY 2D character image, zero 3D GT!)."""
    V, F, cids = combine_hair_parts(parts)
    topo = check_mesh_topology_and_winding(V, F)
    surf = analyze_hair_surfaces(V, F, weld_tol_m=1e-4)
    clear = _compute_skull_clearance(V, obs)

    # Multi-view 2D silhouette evaluation (occlusion-aware on front_0deg where face occludes rear hair!)
    # Compare on head_views AND full_views (so long hair / tails below head crop are verified too!)
    head_ious: Dict[str, float] = {}
    full_ious: Dict[str, float] = {}
    fp_rates: Dict[str, float] = {}
    fn_rates: Dict[str, float] = {}
    view_masks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for vname in VIEWS_5:
        vobs = obs["head_obs"][vname]
        cam = vobs["camera"]
        pr_m = rasterize_parts(parts, cam, use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
        gt_h = vobs["hair_mask"]
        pm = vobs["partmask"]
        # Pixels occupied by face/body/cloth in front of back hair should NOT be counted as false-positive hair bloat
        occ_fg = (pm == PART_FACE_SKIN) | (pm == PART_EYE) | (pm == PART_BODY_SKIN) | (pm == PART_CLOTH)
        # Wait: in front_0deg, predicted hair covering the face where obs is face IS a bangs error (unless occluded rear hair)!
        # So render ONLY non-occluded comparison: for outer silhouette check, evaluate pr_m outside occ_fg vs gt_h,
        # AND evaluate bangs separately via _compute_front_bangs_inference_metrics!
        if vname in ("front_0deg", "oblique_30deg"):
            # Rear hair projects behind the face -> compare on (~occ_fg) region for outer silhouette
            eval_zone = ~occ_fg
            iou_v = compute_mask_iou(pr_m & eval_zone, gt_h & eval_zone)
            fp_v = float(np.sum((pr_m & eval_zone) & (~gt_h)) / max(int(np.sum(gt_h & eval_zone)), 1))
            fn_v = float(np.sum((~pr_m) & (gt_h & eval_zone)) / max(int(np.sum(gt_h & eval_zone)), 1))
        else:
            iou_v = compute_mask_iou(pr_m, gt_h)
            fp_v = float(np.sum(pr_m & (~gt_h)) / max(int(np.sum(gt_h)), 1))
            fn_v = float(np.sum((~pr_m) & gt_h) / max(int(np.sum(gt_h)), 1))
        head_ious[vname] = round(iou_v, 3)
        fp_rates[vname] = round(fp_v, 3)
        fn_rates[vname] = round(fn_v, 3)
        view_masks[vname] = (pr_m, gt_h)

        # Full-body view silhouette for long hair / tails
        fobs = obs["full_obs"][vname]
        pr_fm = rasterize_parts(parts, fobs["camera"], use_region_ids=False, render_rgb=False)["id_map"] == PART_HAIR
        gt_fh = fobs["hair_mask"]
        pm_f = fobs["partmask"]
        occ_f = (pm_f == PART_FACE_SKIN) | (pm_f == PART_EYE) | (pm_f == PART_BODY_SKIN) | (pm_f == PART_CLOTH)
        if vname in ("front_0deg", "oblique_30deg"):
            full_ious[vname] = round(compute_mask_iou(pr_fm & (~occ_f), gt_fh & (~occ_f)), 3)
        else:
            full_ious[vname] = round(compute_mask_iou(pr_fm, gt_fh), 3)

    mean_head_iou = float(np.mean(list(head_ious.values())))
    mean_full_iou = float(np.mean(list(full_ious.values())))
    bangs_inf = _compute_front_bangs_inference_metrics(parts, obs)
    orient_err_deg = _compute_2d_orientation_alignment(parts, obs)

    # Anti-Reward-Hacking Hard Gates
    gate_sil = mean_head_iou >= 0.72 and mean_full_iou >= 0.62
    gate_bangs = bangs_inf["front_bangs_iou"] >= 0.65 and bangs_inf["obs_bangs_tip_corr_r"] >= 0.50
    gate_anti_helmet = surf["top1_card_area_share_pct"] <= 18.0
    gate_multiscale = (
        surf["n_cards"] >= 40
        and surf["n_cards_medium_10_40cm2"] >= 10
        and surf["n_cards_fine_lt10cm2"] >= 4
    )
    gate_orient = orient_err_deg <= 28.0
    gate_clear = clear["pen_vert_pct"] <= 2.0
    gate_topo = bool(topo["passed"])

    # Dense RLVR reward in [0, 1] (zero reward hacking: helmet collapse or bangs failure slashes reward!)
    r_sil = 0.5 * mean_head_iou + 0.5 * mean_full_iou
    r_bangs = 0.5 * bangs_inf["front_bangs_iou"] + 0.5 * max(0.0, bangs_inf["obs_bangs_tip_corr_r"])
    r_orient = max(0.0, 1.0 - orient_err_deg / 45.0)
    r_helmet = 1.0 if surf["top1_card_area_share_pct"] <= 14.0 else max(0.0, 1.0 - (surf["top1_card_area_share_pct"] - 14.0) / 20.0)
    r_scale = (
        0.4 * min(1.0, surf["n_cards"] / 55.0)
        + 0.3 * min(1.0, surf["n_cards_medium_10_40cm2"] / 18.0)
        + 0.3 * min(1.0, surf["n_cards_fine_lt10cm2"] / 8.0)
    )
    r_clear = max(0.0, 1.0 - clear["pen_vert_pct"] / 10.0)

    reward = (
        0.34 * r_sil
        + 0.24 * r_bangs
        + 0.14 * r_orient
        + 0.12 * r_helmet
        + 0.10 * r_scale
        + 0.06 * r_clear
    )
    if not gate_topo:
        reward *= 0.5
    if not gate_anti_helmet:
        reward -= 0.15

    return {
        "reward": round(float(reward), 4),
        "all_gates_passed": bool(gate_sil and gate_bangs and gate_anti_helmet and gate_multiscale and gate_orient and gate_clear and gate_topo),
        "gates": {
            "silhouette": gate_sil,
            "front_bangs": gate_bangs,
            "anti_helmet": gate_anti_helmet,
            "multi_scale": gate_multiscale,
            "orientation_2d": gate_orient,
            "skull_clearance": gate_clear,
            "topology_manifold": gate_topo,
        },
        "mean_head_iou": round(mean_head_iou, 3),
        "mean_full_iou": round(mean_full_iou, 3),
        "head_ious": head_ious,
        "full_ious": full_ious,
        "fp_rates": fp_rates,
        "fn_rates": fn_rates,
        "bangs_inference": bangs_inf,
        "orient_err_deg": orient_err_deg,
        "skull_clearance": clear,
        "surface_stats": {k: v for k, v in surf.items() if not k.startswith("_") and k != "card_areas_cm2"},
        "topology": {
            "n_vertices": topo["n_vertices"],
            "n_faces": topo["n_faces"],
            "n_non_manifold": topo["n_non_manifold_edges"],
            "n_winding_conflicts": topo["n_winding_conflicts"],
            "n_degenerate": topo["n_degenerate"],
        },
        "_view_masks": view_masks,
    }


def render_rlvr_error_map(obs: Dict[str, Any], ver: Dict[str, Any]) -> np.ndarray:
    """Render 4-view Red (FP bloat) / Blue (FN missing) / White (match) error canvas for VLM observation."""
    panels = []
    for vname in ("front_0deg", "left_90deg", "back_180deg", "oblique_30deg"):
        pr_m, gt_m = ver["_view_masks"][vname]
        pm = obs["head_obs"][vname]["partmask"]
        occ_fg = (pm == PART_FACE_SKIN) | (pm == PART_EYE) | (pm == PART_BODY_SKIN) | (pm == PART_CLOTH)
        H, W = gt_m.shape
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        # Show light grey silhouette of face/body for spatial context
        canvas[occ_fg] = (225, 225, 230)
        # True Positive hair = crisp emerald-white
        tp = pr_m & gt_m
        fp = pr_m & (~gt_m) & (~occ_fg if vname in ("front_0deg", "oblique_30deg") else True)
        fn = (~pr_m) & gt_m
        canvas[tp] = (85, 195, 125)
        canvas[fp] = (230, 70, 70)   # RED = fat helmet / over-extended bloat
        canvas[fn] = (65, 125, 235)  # BLUE = missing hair / bangs / tail
        panels.append(canvas)
    return np.concatenate(panels, axis=1)


# ---------------------------------------------------------------------------
# 2. Standardized HairCard-RLVR-Env v1 Interface (reset / step / verify)
# ---------------------------------------------------------------------------
class HairCardRLVREnv:
    """Standard Gym/RLVR-style automated 3D trial-and-error environment for pure anime hair."""

    def __init__(self, dataset_dir: Path = DS_DIR, max_steps: int = 8) -> None:
        self.dataset_dir = dataset_dir
        self.max_steps = max_steps
        self.obs: Optional[Dict[str, Any]] = None
        self.params: HairStyleParams = HairStyleParams()
        self.step_count: int = 0
        self.cards: List[HairCardRecord] = []
        self.parts: List[MeshPart] = []
        self.last_ver: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []

    def reset(self, character_id: str, init_params: Optional[HairStyleParams] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.obs = load_2d_hair_observation(self.dataset_dir, character_id)
        self.params = init_params if init_params is not None else HairStyleParams()
        self.step_count = 0
        self.history = []
        self.cards, self.parts = synthesize_hair_card_set(self.obs, self.params)
        self.last_ver = verify_hair_inference(self.parts, self.obs)
        state_summary = self._build_state_summary()
        return state_summary, self.last_ver

    def step(self, action_delta: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        assert self.obs is not None
        self.step_count += 1
        prev_params = self.params.to_dict()
        prev_reward = float(self.last_ver["reward"]) if self.last_ver else 0.0

        self.params = self.params.apply_delta(action_delta)
        self.cards, self.parts = synthesize_hair_card_set(self.obs, self.params)
        self.last_ver = verify_hair_inference(self.parts, self.obs)

        reward = float(self.last_ver["reward"])
        done = bool(self.step_count >= self.max_steps or (self.last_ver["all_gates_passed"] and reward >= 0.86))
        state_summary = self._build_state_summary()

        rec = {
            "character_id": self.obs["character_id"],
            "step": self.step_count,
            "prev_params": prev_params,
            "action_delta": action_delta,
            "new_params": self.params.to_dict(),
            "prev_reward": round(prev_reward, 4),
            "reward": round(reward, 4),
            "reward_delta": round(reward - prev_reward, 4),
            "all_gates_passed": self.last_ver["all_gates_passed"],
            "gates": self.last_ver["gates"],
            "mean_head_iou": self.last_ver["mean_head_iou"],
            "mean_full_iou": self.last_ver["mean_full_iou"],
            "bangs_inference": self.last_ver["bangs_inference"],
            "orient_err_deg": self.last_ver["orient_err_deg"],
            "top1_card_share_pct": self.last_ver["surface_stats"]["top1_card_area_share_pct"],
            "n_cards": self.last_ver["surface_stats"]["n_cards"],
        }
        self.history.append(rec)
        return state_summary, reward, done, self.last_ver

    def _build_state_summary(self) -> Dict[str, Any]:
        assert self.obs is not None and self.last_ver is not None
        return {
            "character_id": self.obs["character_id"],
            "step": self.step_count,
            "params": self.params.to_dict(),
            "n_appendages_detected": len(self.obs["carved"]["appendages"]),
            "verifier": {k: v for k, v in self.last_ver.items() if not k.startswith("_")},
        }

    def export_hair_obj(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# HairCard-RLVR-Env v1 Export: {self.obs['character_id']} ({len(self.parts)} cards)\n"]
        v_off = 1
        for p in self.parts:
            lines.append(f"g {p.name}\n")
            for v in p.vertices:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for f in p.faces:
                lines.append(f"f {int(f[0]) + v_off} {int(f[1]) + v_off} {int(f[2]) + v_off}\n")
            v_off += len(p.vertices)
        out_path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Decoupled Policy Interface: Local Open-Source VLM + Deterministic RLVR Policy
# ---------------------------------------------------------------------------
class LocalOpenVLMClientPolicy:
    """OpenAI-compatible local uncensored VLM policy client (vLLM / Ollama / llama.cpp / SGLang).

    Zero closed commercial APIs. Sends the 4-view Red/Blue error map + verifier JSON
    and receives a structured JSON HairStyleParams delta action.
    """

    SYSTEM_PROMPT = (
        "You are an expert 3D anime hair modeler operating a HairCard-RLVR environment. "
        "You observe a 4-view visual error map (Green=matched hair, Red=fat-helmet false positive bloat, "
        "Blue=missing hair/bangs/tail) plus JSON verifier metrics. Output ONLY a JSON object with "
        "bounded parameter adjustments (keys like delta_radial_scale_front, delta_radial_scale_side, "
        "delta_radial_scale_back, delta_crown_loft_bias_mm, delta_bangs_tip_z_offset_mm, "
        "delta_side_drop_z_offset_mm, delta_back_drop_z_offset_mm, delta_card_width_scale, "
        "delta_tail_radius_scale, delta_n_medium_cards, delta_n_fine_cards)."
    )

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LOCAL_VLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.model_name = model_name or os.environ.get("LOCAL_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
        self.timeout_s = timeout_s

    def propose_action(self, state_summary: Dict[str, Any], error_map_rgb: np.ndarray) -> Dict[str, Any]:
        buf = io.BytesIO()
        Image.fromarray(error_map_rgb).save(buf, format="PNG")
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": self.model_name,
            "temperature": 0.2,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(state_summary, ensure_ascii=False)},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        # Extract JSON block
        s = text.find("{")
        e = text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s : e + 1])
        return {}


class DeterministicVisualFeedbackPolicy:
    """Closed-loop visual-error RLVR search policy (strictly inference-only, zero 3D GT!).

    Proposes interpretable physics/geometry actions directly from Verifier FP/FN bloat,
    front bangs fringe bias, crown loft, card-share anti-helmet gate, and coordinate probing.
    """

    def __init__(self) -> None:
        self.best_reward = -1.0
        self.best_params: Optional[HairStyleParams] = None
        self.probe_queue: List[Dict[str, Any]] = []

    def reset(self, init_params: HairStyleParams, init_reward: float) -> None:
        self.best_reward = init_reward
        self.best_params = init_params
        self.probe_queue = [
            # Step 1: Tighten radial bloat / loft if FP > FN, or expand slightly if FN > FP
            {"_mode": "fp_fn_balance"},
            # Step 2: Front bangs tip vertical & depth alignment
            {"_mode": "bangs_refine"},
            # Step 3: Side & back silhouette radial tuning (tighter to kill fat helmet!)
            {"delta_radial_scale_side": -0.05, "delta_radial_scale_back": -0.05, "delta_crown_loft_bias_mm": -3.0},
            # Step 4: Alternative radial expansion if hair is fuller / flared
            {"delta_radial_scale_side": +0.04, "delta_radial_scale_back": +0.04, "delta_back_flare_mm": +4.0},
            # Step 5: Card width & multi-scale layering refinement
            {"delta_card_width_scale": -0.10, "delta_n_medium_cards": +6, "delta_n_fine_cards": +4},
            # Step 6: Tail & drop fine-tuning
            {"delta_tail_radius_scale": -0.10, "delta_back_drop_z_offset_mm": -8.0, "delta_side_drop_z_offset_mm": -5.0},
            # Step 7: Ridge thickness & inward curl polish
            {"delta_ridge_thickness_mm": -1.0, "delta_side_curl_inward_mm": +3.5, "delta_layer_radial_spread_mm": -0.8},
        ]

    def run_episode(self, env: HairCardRLVREnv, character_id: str) -> Tuple[HairStyleParams, Dict[str, Any], List[Dict[str, Any]]]:
        state, ver = env.reset(character_id)
        self.reset(env.params, ver["reward"])

        for step_idx, spec in enumerate(self.probe_queue):
            # Always branch from the best verified parameters so bad moves never degrade state (hill-climbing RLVR!)
            env.params = self.best_params
            cur_ver = env.last_ver
            if "_mode" in spec:
                action = self._synthesize_diagnostic_action(spec["_mode"], cur_ver)
            else:
                action = dict(spec)

            _, r_new, done, ver_new = env.step(action)
            if r_new > self.best_reward + 1e-4:
                self.best_reward = r_new
                self.best_params = env.params
            if done:
                break

        # Restore exact best verified state and regenerate clean mesh + final verification
        env.params = self.best_params
        env.cards, env.parts = synthesize_hair_card_set(env.obs, env.params)
        final_ver = verify_hair_inference(env.parts, env.obs)
        env.last_ver = final_ver
        return self.best_params, final_ver, env.history

    @staticmethod
    def _synthesize_diagnostic_action(mode: str, ver: Dict[str, Any]) -> Dict[str, Any]:
        fp = ver["fp_rates"]
        fn = ver["fn_rates"]
        act: Dict[str, Any] = {}
        if mode == "fp_fn_balance":
            # Front/side bloat check
            side_fp = 0.5 * (fp["left_90deg"] + fp["right_270deg"])
            side_fn = 0.5 * (fn["left_90deg"] + fn["right_270deg"])
            if side_fp > side_fn + 0.04:
                act["delta_radial_scale_side"] = -0.06
                act["delta_crown_loft_bias_mm"] = -3.5
            elif side_fn > side_fp + 0.04:
                act["delta_radial_scale_side"] = +0.05
            back_fp, back_fn = fp["back_180deg"], fn["back_180deg"]
            if back_fp > back_fn + 0.04:
                act["delta_radial_scale_back"] = -0.06
            elif back_fn > back_fp + 0.04:
                act["delta_radial_scale_back"] = +0.05
            if ver["surface_stats"]["top1_card_area_share_pct"] > 15.0:
                act["delta_n_macro_back"] = +4
                act["delta_card_width_scale"] = -0.08
            if not act:
                act["delta_crown_loft_bias_mm"] = -2.0
        elif mode == "bangs_refine":
            bi = ver["bangs_inference"]
            # Positive bias_px -> pred bangs hang lower -> lift z_offset up!
            bias_px = float(bi["obs_bangs_tip_bias_px"])
            # ~1 px is ~1.1 mm on head_views
            act["delta_bangs_tip_z_offset_mm"] = float(np.clip(bias_px * 0.9, -15.0, 15.0))
            if fp["front_0deg"] > fn["front_0deg"] + 0.03:
                act["delta_radial_scale_front"] = -0.05
                act["delta_bangs_depth_offset_mm"] = -3.0
            elif fn["front_0deg"] > fp["front_0deg"] + 0.03:
                act["delta_radial_scale_front"] = +0.04
        return act


# ---------------------------------------------------------------------------
# 4. Full 6-Character Head-Removed Benchmark (HairCard-RLVR v1 vs Unit 3 v2.2)
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)

    # Load Unit 3 v2.2 forensic baseline verbatim for exact paired comparison
    v22_rows: Dict[str, Dict[str, float]] = {}
    with (DATA_DIR / "hair_only_forensic_audit.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v22_rows[r["character_id"]] = {k: (float(v) if k != "character_id" else v) for k, v in r.items()}

    # Palette identical to hair_surface_forensic_audit.py for visual continuity
    rng_pal = np.random.default_rng(2026)
    base_tab = (plt.cm.tab20(np.linspace(0, 1, 20))[:, :3] * 255).astype(np.uint8)
    extra = rng_pal.integers(55, 230, size=(240, 3), dtype=np.uint8)
    palette = np.vstack([base_tab, extra])

    env = HairCardRLVREnv(DS_DIR, max_steps=8)
    policy = DeterministicVisualFeedbackPolicy()

    all_trajectories: List[Dict[str, Any]] = []
    rows_v1: List[Dict[str, Any]] = []
    gt_pts_aligned: Dict[str, np.ndarray] = {}
    pr_pts_aligned: Dict[str, np.ndarray] = {}
    gallery_imgs: Dict[str, Dict[str, np.ndarray]] = {}
    v22_gallery_imgs: Dict[str, Dict[str, np.ndarray]] = {}
    rsi_zone_telemetry: Dict[str, List[Dict[str, Any]]] = {
        "Crown_AntiHelmet": [],
        "Front_Bangs": [],
        "MultiScale_Topology": [],
        "Silhouette_5View": [],
        "Orientation_2D": [],
        "Skull_Clearance": [],
    }

    # Also load v2.2 hair meshes for side-by-side gallery comparison
    from unit_pipeline.hair_surface_forensic_audit import load_pred_hair_only

    for cid in CHARS:
        tc = time.time()
        best_params, inf_ver, hist = policy.run_episode(env, cid)
        all_trajectories.extend(hist)

        # Save optimized head-removed HairCardSet OBJ + visual error map
        env.export_hair_obj(OUT_MESH_DIR / f"{cid}_hair_only.obj")
        err_map = render_rlvr_error_map(env.obs, inf_ver)
        Image.fromarray(err_map).save(OUT_MESH_DIR / f"{cid}_rlvr_error_map.png")

        # Strict offline GT Forensic Audit (EXACT same pipeline as hair_surface_forensic_audit.py!)
        V_gt, F_gt, align_cfg = load_gt_hair_only_aligned(cid)
        V_pr, F_pr, _ = combine_hair_parts(env.parts)
        V_v22, F_v22, _ = load_pred_hair_only(cid, include_scalp_backing=True)

        gt_surf = analyze_hair_surfaces(V_gt, F_gt, weld_tol_m=1e-4)
        pr_surf = analyze_hair_surfaces(V_pr, F_pr, weld_tol_m=1e-4)
        v22_surf = analyze_hair_surfaces(V_v22, F_v22, weld_tol_m=1e-4)

        pts_gt, nrm_gt = sample_surface_points(gt_surf["_Vw"], gt_surf["_Fw"], n_samples=12000, seed=101)
        pts_pr, nrm_pr = sample_surface_points(pr_surf["_Vw"], pr_surf["_Fw"], n_samples=12000, seed=202)

        m3d_world = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr, nrm_pr)

        gtq = json.loads((DS_DIR / cid / "gt_quantization.json").read_text())
        gt_ho = np.asarray(gtq["head_origin_m"], dtype=np.float64)
        gt_hc = gt_ho + np.array([0.0, 0.5 * gtq["skull_depth_m"], 0.55 * gtq["skull_height_m"]])
        pr_crown = np.array([np.median(pts_pr[:, 0]), np.median(pts_pr[:, 1]), np.percentile(pts_pr[:, 2], 98.0)])
        gt_crown = np.array([np.median(pts_gt[:, 0]), np.median(pts_gt[:, 1]), np.percentile(pts_gt[:, 2], 98.0)])
        shift = gt_crown - pr_crown
        pts_pr_al = pts_pr + shift[None, :]
        m3d_aligned = compute_3d_surface_metrics(pts_gt, nrm_gt, pts_pr_al, nrm_pr)

        m_f_gt = pts_gt[:, 1] < gt_hc[1]
        m_f_pr = pts_pr_al[:, 1] < gt_hc[1]
        m3d_front = compute_3d_surface_metrics(pts_gt[m_f_gt], nrm_gt[m_f_gt], pts_pr_al[m_f_pr], nrm_pr[m_f_pr])

        gt_pts_aligned[cid] = pts_gt - gt_crown[None, :]
        pr_pts_aligned[cid] = pts_pr - pr_crown[None, :]

        # Head-removed 2D features & card-colored renders across 5 views
        cams = json.loads((DS_DIR / cid / "cameras_and_keypoints_2d.json").read_text())["head_views"]
        gt_part = _make_card_colored_part(gt_surf["_Vw"], gt_surf["_Fw"], gt_surf["_f_rank"], "gt_hair_only")
        pr_part = _make_card_colored_part(pr_surf["_Vw"], pr_surf["_Fw"], pr_surf["_f_rank"], "pr_v1_hair_only")
        v22_part = _make_card_colored_part(v22_surf["_Vw"], v22_surf["_Fw"], v22_surf["_f_rank"], "pr_v22_hair_only")

        ious_5 = {}
        edge_dens_pr = []
        gallery_imgs[cid] = {}
        v22_gallery_imgs[cid] = {}
        for vname in VIEWS_5:
            cam = cams[vname]["camera"]
            im_gt, mk_gt, _ = _render_card_colored(gt_part, cam, palette)
            im_pr, mk_pr, zb_pr = _render_card_colored(pr_part, cam, palette)
            ious_5[vname] = round(compute_mask_iou(mk_pr, mk_gt), 3)
            edge_dens_pr.append(_internal_depth_edge_density(mk_pr, zb_pr, jump_m=0.006))
            if vname in ("front_0deg", "left_90deg", "oblique_30deg"):
                im_v22, _, _ = _render_card_colored(v22_part, cam, palette)
                gallery_imgs[cid][f"gt_{vname}"] = im_gt
                gallery_imgs[cid][f"pr_{vname}"] = im_pr
                v22_gallery_imgs[cid][f"v22_{vname}"] = im_v22

        bangs_gt_audit = _front_bangs_profile_correlation(gt_part, pr_part, cams["front_0deg"]["camera"], float(gt_hc[1]))

        # Record RSI Quadrant Telemetry per sub-gate
        gates = inf_ver["gates"]
        rsi_zone_telemetry["Crown_AntiHelmet"].append({"cid": cid, "pass": gates["anti_helmet"], "top1_pct": pr_surf["top1_card_area_share_pct"]})
        rsi_zone_telemetry["Front_Bangs"].append({"cid": cid, "pass": gates["front_bangs"], "gt_bangs_r": bangs_gt_audit["bangs_tip_corr_r"], "obs_bangs_r": inf_ver["bangs_inference"]["obs_bangs_tip_corr_r"]})
        rsi_zone_telemetry["MultiScale_Topology"].append({"cid": cid, "pass": gates["multi_scale"] and gates["topology_manifold"], "n_cards": pr_surf["n_cards"], "n_fine": pr_surf["n_cards_fine_lt10cm2"]})
        rsi_zone_telemetry["Silhouette_5View"].append({"cid": cid, "pass": gates["silhouette"], "head_iou": inf_ver["mean_head_iou"], "full_iou": inf_ver["mean_full_iou"]})
        rsi_zone_telemetry["Orientation_2D"].append({"cid": cid, "pass": gates["orientation_2d"], "orient_err_deg": inf_ver["orient_err_deg"]})
        rsi_zone_telemetry["Skull_Clearance"].append({"cid": cid, "pass": gates["skull_clearance"], "pen_pct": inf_ver["skull_clearance"]["pen_vert_pct"]})

        v22 = v22_rows[cid]
        row = {
            "character_id": cid,
            "rlvr_reward": inf_ver["reward"],
            "rlvr_all_gates": int(inf_ver["all_gates_passed"]),
            "n_appendages": len(env.obs["carved"]["appendages"]),
            "gt_n_cards": gt_surf["n_cards"],
            "v22_n_cards": int(v22["pr_n_cards"]),
            "v1_n_cards": pr_surf["n_cards"],
            "v1_cards_macro": pr_surf["n_cards_macro_ge40cm2"],
            "v1_cards_medium": pr_surf["n_cards_medium_10_40cm2"],
            "v1_cards_fine": pr_surf["n_cards_fine_lt10cm2"],
            "v1_n_tris": pr_surf["n_tris"],
            "v1_area_cm2": pr_surf["total_area_cm2"],
            "v1_layering_ratio": pr_surf["layering_ratio"],
            "gt_top1_share_pct": gt_surf["top1_card_area_share_pct"],
            "v22_top1_share_pct": v22["pr_top1_card_share_pct"],
            "v1_top1_share_pct": pr_surf["top1_card_area_share_pct"],
            "v1_sharp_edge_pct": pr_surf["sharp_edge_gt30deg_pct"],
            "v22_world_cd_mm": v22["world_cd_sym_mm"],
            "v1_world_cd_mm": m3d_world["cd_sym_mm"],
            "v22_al_cd_mm": v22["al_cd_sym_mm"],
            "v1_al_cd_mm": m3d_aligned["cd_sym_mm"],
            "v22_al_hd95_mm": v22["al_hd95_mm"],
            "v1_al_hd95_mm": m3d_aligned["hd95_mm"],
            "v22_fscore_5mm": v22["al_fscore_5mm"],
            "v1_fscore_5mm": m3d_aligned["fscore_5mm"],
            "v22_fscore_10mm": v22["al_fscore_10mm"],
            "v1_fscore_10mm": m3d_aligned["fscore_10mm"],
            "v22_normal_err_deg": v22["al_normal_err_deg"],
            "v1_normal_err_deg": m3d_aligned["normal_err_deg"],
            "v22_front_cd_mm": v22["front_bangs_cd_sym_mm"],
            "v1_front_cd_mm": m3d_front["cd_sym_mm"],
            "v22_hair_5view_iou": v22["hair_only_5view_iou"],
            "v1_hair_5view_iou": round(float(np.mean(list(ious_5.values()))), 3),
            "v22_front_half_iou": v22["front_half_hair_iou"],
            "v1_front_half_iou": bangs_gt_audit["front_half_hair_iou"],
            "v22_bangs_r": v22["bangs_tip_corr_r"],
            "v1_bangs_r": bangs_gt_audit["bangs_tip_corr_r"],
            "v22_bangs_mae_px": v22["bangs_tip_mae_px"],
            "v1_bangs_mae_px": bangs_gt_audit["bangs_tip_mae_px"],
            "v1_orient_err_deg": inf_ver["orient_err_deg"],
            "v1_depth_edge_pct": round(100.0 * float(np.mean(edge_dens_pr)), 2),
        }
        rows_v1.append(row)
        print(
            f"[{cid:16s}] ({time.time()-tc:4.1f}s) R={inf_ver['reward']:.3f} gates={inf_ver['all_gates_passed']} "
            f"cards={pr_surf['n_cards']} (M/m/F={pr_surf['n_cards_macro_ge40cm2']}/{pr_surf['n_cards_medium_10_40cm2']}/{pr_surf['n_cards_fine_lt10cm2']}) "
            f"top1={pr_surf['top1_card_area_share_pct']:.1f}% (v2.2 {v22['pr_top1_card_share_pct']:.1f}%) | "
            f"CD={m3d_aligned['cd_sym_mm']:.2f}mm (v2.2 {v22['al_cd_sym_mm']:.2f}) | "
            f"F5={m3d_aligned['fscore_5mm']:.3f} (v2.2 {v22['al_fscore_5mm']:.3f}) | "
            f"Nerr={m3d_aligned['normal_err_deg']:.1f}deg (v2.2 {v22['al_normal_err_deg']:.1f}) | "
            f"Bangs_r={bangs_gt_audit['bangs_tip_corr_r']:.3f} (v2.2 {v22['bangs_tip_corr_r']:.3f}) | "
            f"App={len(env.obs['carved']['appendages'])}"
        )

    # Cross-character 6x6 Pred-vs-GT retrieval matrix (anti-template-collapse audit!)
    n_c = len(CHARS)
    pr_gt_mat = np.zeros((n_c, n_c), dtype=np.float64)
    gt_gt_mat = np.zeros((n_c, n_c), dtype=np.float64)
    pr_pr_mat = np.zeros((n_c, n_c), dtype=np.float64)

    def _cd_mm(a: np.ndarray, b: np.ndarray) -> float:
        d1 = cKDTree(b).query(a, k=1)[0]
        d2 = cKDTree(a).query(b, k=1)[0]
        return float(0.5 * (np.mean(d1) + np.mean(d2)) * 1000.0)

    for i, ci in enumerate(CHARS):
        for j, cj in enumerate(CHARS):
            pr_gt_mat[i, j] = round(_cd_mm(pr_pts_aligned[ci], gt_pts_aligned[cj]), 2)
            gt_gt_mat[i, j] = round(_cd_mm(gt_pts_aligned[ci], gt_pts_aligned[cj]), 2)
            pr_pr_mat[i, j] = round(_cd_mm(pr_pts_aligned[ci], pr_pts_aligned[cj]), 2)

    rank1_hits = int(sum(int(np.argmin(pr_gt_mat[i])) == i for i in range(n_c)))
    off_diag = ~np.eye(n_c, dtype=bool)
    gt_div = float(np.mean(gt_gt_mat[off_diag]))
    pr_div = float(np.mean(pr_pr_mat[off_diag]))

    # Aggregate summary printout
    def _mean(k: str) -> float:
        return float(np.mean([r[k] for r in rows_v1]))

    print("\n================ AGGREGATE HEAD-REMOVED COMPARISON (n=6 GT VRMs) ================")
    print(f"  Connected Cards   : GT={_mean('gt_n_cards'):.1f} | v2.2={_mean('v22_n_cards'):.1f} -> RLVR v1={_mean('v1_n_cards'):.1f} "
          f"(Macro={_mean('v1_cards_macro'):.1f}, Med={_mean('v1_cards_medium'):.1f}, Fine={_mean('v1_cards_fine'):.1f})")
    print(f"  Top-1 Card Share  : GT={_mean('gt_top1_share_pct'):.1f}% | v2.2={_mean('v22_top1_share_pct'):.1f}% -> RLVR v1={_mean('v1_top1_share_pct'):.1f}%")
    print(f"  World 3D CD (mm)  : v2.2={_mean('v22_world_cd_mm'):.2f} -> RLVR v1={_mean('v1_world_cd_mm'):.2f}")
    print(f"  Aligned 3D CD (mm): v2.2={_mean('v22_al_cd_mm'):.2f} -> RLVR v1={_mean('v1_al_cd_mm'):.2f}")
    print(f"  Aligned HD95 (mm) : v2.2={_mean('v22_al_hd95_mm'):.2f} -> RLVR v1={_mean('v1_al_hd95_mm'):.2f}")
    print(f"  F-Score @ 5 mm    : v2.2={_mean('v22_fscore_5mm'):.3f} -> RLVR v1={_mean('v1_fscore_5mm'):.3f}")
    print(f"  F-Score @ 10 mm   : v2.2={_mean('v22_fscore_10mm'):.3f} -> RLVR v1={_mean('v1_fscore_10mm'):.3f}")
    print(f"  Normal Err (deg)  : v2.2={_mean('v22_normal_err_deg'):.2f} -> RLVR v1={_mean('v1_normal_err_deg'):.2f}")
    print(f"  Front-Zone CD (mm): v2.2={_mean('v22_front_cd_mm'):.2f} -> RLVR v1={_mean('v1_front_cd_mm'):.2f}")
    print(f"  5-View Hair IoU   : v2.2={_mean('v22_hair_5view_iou'):.3f} -> RLVR v1={_mean('v1_hair_5view_iou'):.3f}")
    print(f"  Front-Half IoU    : v2.2={_mean('v22_front_half_iou'):.3f} -> RLVR v1={_mean('v1_front_half_iou'):.3f}")
    print(f"  Bangs Tip Corr r  : v2.2={_mean('v22_bangs_r'):.3f} -> RLVR v1={_mean('v1_bangs_r'):.3f}")
    print(f"  Bangs Tip MAE (px): v2.2={_mean('v22_bangs_mae_px'):.2f} -> RLVR v1={_mean('v1_bangs_mae_px'):.2f}")
    print(f"  Rank-1 Retrieval  : v2.2=4/6 -> RLVR v1={rank1_hits}/6 | Diversity Ratio={pr_div/max(gt_div,1e-6):.3f} ({pr_div:.1f}/{gt_div:.1f} mm)")
    print(f"  RLVR Trajectories : {len(all_trajectories)} steps logged in {time.time()-t0:.1f}s")

    # Save CSV, JSON, JSONL trajectories, and RSI Quadrant Telemetry
    csv_path = DATA_DIR / "hair_rlvr_v1_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_v1[0].keys()))
        w.writeheader()
        w.writerows(rows_v1)

    with (DATA_DIR / "hair_rlvr_trajectories.jsonl").open("w", encoding="utf-8") as f:
        for tr in all_trajectories:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    # Compute RSI Quadrant summary per gate
    rsi_summary = {}
    for gname, items in rsi_zone_telemetry.items():
        hit_rate = float(np.mean([1.0 if x["pass"] else 0.0 for x in items]))
        quadrant = "Q1_HighAI_LowHuman" if hit_rate >= 0.80 else ("Q2_ActivationNeeded" if hit_rate >= 0.50 else "Q3_ExpertDemoNeeded")
        rsi_summary[gname] = {
            "ai_hit_rate": round(hit_rate, 3),
            "n_passed": int(sum(1 for x in items if x["pass"])),
            "n_total": len(items),
            "rsi_quadrant": quadrant,
            "per_character": items,
        }
    (DATA_DIR / "hair_rsi_quadrant_telemetry.json").write_text(json.dumps(rsi_summary, indent=2, ensure_ascii=False))

    audit_summary = {
        "rows": rows_v1,
        "aggregates": {
            "v22_al_cd_mm": round(_mean("v22_al_cd_mm"), 2),
            "v1_al_cd_mm": round(_mean("v1_al_cd_mm"), 2),
            "v22_fscore_5mm": round(_mean("v22_fscore_5mm"), 3),
            "v1_fscore_5mm": round(_mean("v1_fscore_5mm"), 3),
            "v22_fscore_10mm": round(_mean("v22_fscore_10mm"), 3),
            "v1_fscore_10mm": round(_mean("v1_fscore_10mm"), 3),
            "v22_normal_err_deg": round(_mean("v22_normal_err_deg"), 2),
            "v1_normal_err_deg": round(_mean("v1_normal_err_deg"), 2),
            "v22_bangs_r": round(_mean("v22_bangs_r"), 3),
            "v1_bangs_r": round(_mean("v1_bangs_r"), 3),
            "v22_top1_share_pct": round(_mean("v22_top1_share_pct"), 1),
            "v1_top1_share_pct": round(_mean("v1_top1_share_pct"), 1),
            "rank1_hits": rank1_hits,
            "gt_inter_diversity_mm": round(gt_div, 2),
            "pr_inter_diversity_mm": round(pr_div, 2),
            "diversity_ratio": round(pr_div / max(gt_div, 1e-6), 3),
        },
        "pr_gt_cd_mm": pr_gt_mat.tolist(),
        "chars": CHARS,
    }
    (DATA_DIR / "hair_rlvr_v1_audit.json").write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # Render Figure 1: Head-Removed 6x6 Visual Comparison Gallery
    # Columns: GT Front | v2.2 Front | RLVR v1 Front | GT Left | v2.2 Left | RLVR v1 Left
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(6, 6, figsize=(16.5, 16.2), dpi=160, facecolor="white")
    col_titles = [
        "GT Front (Cards)",
        "Unit 3 v2.2 Front",
        "HairCard-RLVR v1 Front",
        "GT Left (Cards)",
        "Unit 3 v2.2 Left",
        "HairCard-RLVR v1 Left",
    ]
    col_colors = ["#1b5e20", "#b71c1c", "#0d47a1", "#1b5e20", "#b71c1c", "#0d47a1"]
    for c_i, (t, tc) in enumerate(zip(col_titles, col_colors)):
        axes[0, c_i].set_title(t, fontsize=10.5, fontweight="bold", color=tc, pad=8)

    for r_i, cid in enumerate(CHARS):
        row = rows_v1[r_i]
        imgs = [
            gallery_imgs[cid]["gt_front_0deg"],
            v22_gallery_imgs[cid]["v22_front_0deg"],
            gallery_imgs[cid]["pr_front_0deg"],
            gallery_imgs[cid]["gt_left_90deg"],
            v22_gallery_imgs[cid]["v22_left_90deg"],
            gallery_imgs[cid]["pr_left_90deg"],
        ]
        for c_i, im in enumerate(imgs):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc")
                sp.set_linewidth(0.8)
        axes[r_i, 0].set_ylabel(
            f"{cid}\nCD: {row['v22_al_cd_mm']:.1f}→{row['v1_al_cd_mm']:.1f}mm\nBangs r: {row['v22_bangs_r']:.2f}→{row['v1_bangs_r']:.2f}",
            fontsize=8.5,
            fontweight="bold",
            labelpad=6,
        )

    fig.suptitle("Head-Removed Hair Comparison: GT vs Unit 3 v2.2 vs HairCard-RLVR v1", fontsize=13.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.945, bottom=0.015, wspace=0.06, hspace=0.08)
    for ext in ("png", "svg"):
        fig.savefig(ASSETS_DIR / f"hair_rlvr_v1_vs_v22_gallery.{ext}", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Render Figure 2: 4-Panel Quantitative Upgrade Diagnostics
    # ------------------------------------------------------------------
    fig2, ax2 = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=170, facecolor="white")
    short_c = [c.replace("_VRM1", "").replace("Anima_", "") for c in CHARS]
    x = np.arange(n_c)
    bw = 0.26

    # Panel A: 3D Crown-Aligned Chamfer Distance (mm) — Lower is Better
    a = ax2[0, 0]
    v22_cd = [r["v22_al_cd_mm"] for r in rows_v1]
    v1_cd = [r["v1_al_cd_mm"] for r in rows_v1]
    a.bar(x - 0.18, v22_cd, 0.34, label=f"Unit 3 v2.2 (mean {np.mean(v22_cd):.2f} mm)", color="#d9534f", edgecolor="#7f1d1d")
    a.bar(x + 0.18, v1_cd, 0.34, label=f"HairCard-RLVR v1 (mean {np.mean(v1_cd):.2f} mm)", color="#1e88e5", edgecolor="#0d47a1")
    a.set_xticks(x)
    a.set_xticklabels(short_c, fontsize=9)
    a.set_ylabel("Aligned 3D Chamfer Distance (mm)", fontsize=9.5)
    a.set_title("A. Head-Removed 3D Surface Error (Lower Better)", fontsize=10.5, fontweight="bold")
    a.set_ylim(0, max(max(v22_cd), max(v1_cd)) * 1.24)
    a.grid(axis="y", alpha=0.3, linestyle="--")
    a.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel B: Front Bangs Tip Correlation r & Anti-Helmet Top-1 Card Share (%)
    b = ax2[0, 1]
    v22_br = [r["v22_bangs_r"] for r in rows_v1]
    v1_br = [r["v1_bangs_r"] for r in rows_v1]
    b.bar(x - 0.18, v22_br, 0.34, label=f"Unit 3 v2.2 (mean r={np.mean(v22_br):.3f})", color="#d9534f", edgecolor="#7f1d1d")
    b.bar(x + 0.18, v1_br, 0.34, label=f"HairCard-RLVR v1 (mean r={np.mean(v1_br):.3f})", color="#2e7d32", edgecolor="#1b5e20")
    b.axhline(0.0, color="#444444", lw=0.8)
    b.set_xticks(x)
    b.set_xticklabels(short_c, fontsize=9)
    b.set_ylabel("Front Bangs Tip Profile Correlation (r)", fontsize=9.5)
    b.set_title("B. Front Bangs Cutout Fidelity (Higher Better)", fontsize=10.5, fontweight="bold")
    b.set_ylim(min(-0.2, min(v22_br + v1_br) - 0.1), 1.15)
    b.grid(axis="y", alpha=0.3, linestyle="--")
    b.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel C: Monolithic Helmet Dominance (Top-1 Card Area Share %)
    c = ax2[1, 0]
    gt_t1 = [r["gt_top1_share_pct"] for r in rows_v1]
    v22_t1 = [r["v22_top1_share_pct"] for r in rows_v1]
    v1_t1 = [r["v1_top1_share_pct"] for r in rows_v1]
    c.bar(x - bw, gt_t1, bw, label=f"GT VRM (mean {np.mean(gt_t1):.1f}%)", color="#43a047")
    c.bar(x, v22_t1, bw, label=f"Unit 3 v2.2 (mean {np.mean(v22_t1):.1f}%)", color="#d9534f")
    c.bar(x + bw, v1_t1, bw, label=f"HairCard-RLVR v1 (mean {np.mean(v1_t1):.1f}%)", color="#1e88e5")
    c.axhline(18.0, color="#e65100", linestyle="--", lw=1.2, label="Anti-Helmet Gate (18%)")
    c.set_xticks(x)
    c.set_xticklabels(short_c, fontsize=9)
    c.set_ylabel("Top-1 Card Area Share (%)", fontsize=9.5)
    c.set_title("C. Anti-Helmet Elimination (Top-1 Card Share)", fontsize=10.5, fontweight="bold")
    c.set_ylim(0, max(max(v22_t1), max(gt_t1)) * 1.25)
    c.grid(axis="y", alpha=0.3, linestyle="--")
    c.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel D: 6x6 Pred-vs-GT Cross-Character Retrieval Matrix (mm)
    d = ax2[1, 1]
    im_hm = d.imshow(pr_gt_mat, cmap="YlGnBu_r", vmin=4.0, vmax=max(35.0, float(np.percentile(pr_gt_mat, 90))))
    d.set_xticks(range(n_c))
    d.set_yticks(range(n_c))
    d.set_xticklabels(short_c, rotation=28, ha="right", fontsize=8.5)
    d.set_yticklabels(short_c, fontsize=8.5)
    d.set_xlabel("Ground-Truth Hair Target", fontsize=9.5)
    d.set_ylabel("HairCard-RLVR v1 Prediction", fontsize=9.5)
    d.set_title(f"D. Cross-Character Retrieval (Rank-1: {rank1_hits}/6)", fontsize=10.5, fontweight="bold")
    for i in range(n_c):
        best_j = int(np.argmin(pr_gt_mat[i]))
        for j in range(n_c):
            val = pr_gt_mat[i, j]
            fw = "bold" if j == best_j else "normal"
            col = "white" if val < 15.0 else "black"
            d.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8, fontweight=fw, color=col)
    cb = fig2.colorbar(im_hm, ax=d, fraction=0.046, pad=0.04)
    cb.set_label("Aligned CD (mm)", fontsize=8.5)

    fig2.suptitle("HairCard-RLVR v1 vs Unit 3 v2.2 Quantitative Benchmark", fontsize=13, fontweight="bold", y=0.975)
    fig2.subplots_adjust(left=0.06, right=0.95, top=0.91, bottom=0.09, wspace=0.25, hspace=0.32)
    for ext in ("png", "svg"):
        fig2.savefig(ASSETS_DIR / f"hair_rlvr_v1_vs_v22_metrics.{ext}", dpi=170)
    plt.close(fig2)
    print(f"\nSaved gallery: {ASSETS_DIR / 'hair_rlvr_v1_vs_v22_gallery.png'}")
    print(f"Saved metrics: {ASSETS_DIR / 'hair_rlvr_v1_vs_v22_metrics.png'}")


if __name__ == "__main__":
    main()
