# SPDX-License-Identifier: GPL-3.0-or-later
"""Task Registry (6 Head-Removed VRMs + Custom 2D Sheets) & Top-Down Semantic Search Baseline.

Strictly separates 2D inference observations (passed to `HairCraftEnv`) from offline 3D GT
paths (used ONLY by `audit_against_gt_3d_offline` after episode termination).

`HeuristicBlueprintSearchPolicy` demonstrates a 100% Top-Down Semantic Artist Workflow
(ZERO point-cloud strip-fitting, ZERO 3D GT leakage) using only `HairCraftDSL` verbs:
  Stage 0 (Blueprint) -> Stage 1 (Macro Blockout + Monotonic Refine)
  -> Stage 2 (Clump Split + Layered Sculpt) -> Stage 3 (Wisps + Normal Proxy -> Done).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .env import BaseHairPolicy
from .schema import HairCraftProgram, SkullFrame, ToolAction

DEFAULT_DATASET_DIR = Path("/home/sandbox/workspace/mrelay_research/data/anime3d_gt_dataset")
VRM_BENCHMARK_CHARS: Tuple[str, ...] = (
    "Anima_SampleA",
    "Anima_SampleB",
    "Anima_SampleC",
    "SeedSan_VRM1",
    "Sharp_Moonlight",
    "TwistSample_VRM1",
)
VIEWS_4: Tuple[str, ...] = ("front_0deg", "left_90deg", "right_270deg", "back_180deg")
# Verified against unit0_decomposer.PART_HAIR and dataset partmasks:
# 0=bg, 1=face/head, 2=eyes, 3=hair, 4=neck/body skin, 5=clothing, 6=accessories
PART_HAIR_ID = 3


@dataclass
class HairCraftTask:
    """Single hair-authoring benchmark task (strictly 2D observations during rollout)."""

    character_id: str
    skull: SkullFrame
    views_obs: Dict[str, Dict[str, Any]]
    tier: str = "tier_a_vrm"
    gt_dir: Optional[Path] = None

    @classmethod
    def from_2d_masks(
        cls,
        character_id: str,
        skull: SkullFrame,
        views_obs: Dict[str, Dict[str, Any]],
    ) -> "HairCraftTask":
        """Create a Tier-B pure 2D concept-art task with no 3D GT."""
        return cls(character_id=character_id, skull=skull, views_obs=views_obs, tier="tier_b_2d", gt_dir=None)


def load_vrm_benchmark_tasks(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    character_ids: Sequence[str] = VRM_BENCHMARK_CHARS,
    view_set: str = "head_views",
) -> List[HairCraftTask]:
    """Load the 6 VRM tasks using strictly 2D masks, RGBs, cameras & canonical skull frame."""
    tasks: List[HairCraftTask] = []
    for cid in character_ids:
        cdir = dataset_dir / cid
        cams = json.loads((cdir / "cameras_and_keypoints_2d.json").read_text(encoding="utf-8"))
        gtq = json.loads((cdir / "gt_quantization.json").read_text(encoding="utf-8"))

        ho = np.asarray(gtq["head_origin_m"], dtype=np.float64)
        hw = float(gtq["head_width_m"])
        hd = float(gtq["skull_depth_m"])
        hh = float(gtq["skull_height_m"])
        head_center = ho + np.array([0.0, 0.5 * hd, 0.55 * hh], dtype=np.float64)
        skull_radii = np.array([0.50 * hw, 0.50 * hd, 0.49 * hh], dtype=np.float64)
        skull = SkullFrame(
            center_m=(float(head_center[0]), float(head_center[1]), float(head_center[2])),
            radii_m=(float(skull_radii[0]), float(skull_radii[1]), float(skull_radii[2])),
        )

        prefix = "head" if view_set == "head_views" else "full"
        views_obs: Dict[str, Dict[str, Any]] = {}
        for vname in VIEWS_4:
            pm_path = cdir / f"{prefix}_{vname}_partmask.png"
            rgb_path = cdir / f"{prefix}_{vname}_rgb.png"
            pm = np.asarray(Image.open(pm_path))
            hair_m = (pm == PART_HAIR_ID)
            # Non-hair character foreground (chin/jaw/neck/torso/clothes — strictly 2D segmentation)
            body_occ = (pm > 0) & (pm != PART_HAIR_ID)
            rgb = np.asarray(Image.open(rgb_path).convert("RGB")) if rgb_path.exists() else None
            cam = cams[view_set][vname]["camera"]
            views_obs[vname] = {
                "camera": cam,
                "hair_mask": hair_m,
                "rgb": rgb,
                "occluder_mask": body_occ,
                "occlude_with_skull": True,
            }

        tasks.append(HairCraftTask(character_id=cid, skull=skull, views_obs=views_obs, tier="tier_a_vrm", gt_dir=cdir))
    return tasks


# ---------------------------------------------------------------------------
# 2D Mask Structural Analyzer (Pure 2D Silhouette Reading — ZERO Point Clouds!)
# ---------------------------------------------------------------------------
def _analyze_2d_hair_blueprint(skull: SkullFrame, views_obs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Read macro silhouette dimensions, bangs hem, side depth, and twin-tail lobes from 2D masks."""
    c = np.asarray(skull.center_m, dtype=np.float64)
    r = np.asarray(skull.radii_m, dtype=np.float64)
    r_mean = float(np.mean(r))

    def _z_to_dome_arc_mm(z_target: float, root_el_deg: float = 72.0) -> float:
        """Exact geodesic arc length along skull dome from root_el_deg down to z_target (+ hang if below equator)."""
        sin_el = float(np.clip((z_target - c[2]) / max(r[2], 1e-4), -0.99, 0.99))
        el_target_deg = math.degrees(math.asin(sin_el))
        el_on_dome = max(-18.0, el_target_deg)
        arc_m = math.radians(max(5.0, root_el_deg - el_on_dome)) * (r_mean + 0.010)
        z_dome_bot = c[2] + (r[2] + 0.010) * math.sin(math.radians(el_on_dome))
        hang_m = max(0.0, z_dome_bot - z_target)
        return (arc_m + hang_m) * 1000.0

    def _mask_profile(vname: str, n_cols: int = 7) -> Dict[str, Any]:
        default_res = {
            "top_z": c[2] + r[2] * 1.15,
            "bot_z": c[2] - r[2] * 1.15,
            "span_neg": r[0] * 1.25,
            "span_pos": r[0] * 1.25,
            "lower_span_neg": r[0] * 1.20,
            "lower_span_pos": r[0] * 1.20,
            "col_z_bot": [c[2] - r[2] * 0.2] * n_cols,
            "col_clipped": [False] * n_cols,
            "bottom_clipped": False,
        }
        if vname not in views_obs:
            return default_res
        m = np.asarray(views_obs[vname]["hair_mask"], dtype=bool)
        cam = views_obs[vname]["camera"]
        H, W = m.shape
        ppm = float(cam["px_per_m"])
        cc = np.asarray(cam["center_xyz_m"], dtype=np.float64)
        ys, xs = np.where(m)
        if len(ys) < 20:
            return default_res

        top_z = cc[2] + (0.5 * H - float(np.percentile(ys, 0.8))) / ppm
        bot_z = cc[2] + (0.5 * H - float(np.percentile(ys, 99.2))) / ppm
        bottom_clipped = int(np.sum(m[-3:, :])) > 12

        # Horizontal extents relative to skull center projected into this view
        r_vec = np.asarray(cam["right_vec"], dtype=np.float64)
        c_cam_x = float(np.dot(c - cc, r_vec))
        c_px_x = 0.5 * W + c_cam_x * ppm
        c_px_y = 0.5 * H - (c[2] - cc[2]) * ppm

        rel_x_m = (xs.astype(np.float64) - c_px_x) / ppm
        span_neg = max(0.02, float(-np.percentile(rel_x_m, 1.0)))
        span_pos = max(0.02, float(np.percentile(rel_x_m, 99.0)))

        # Lower half (below skull center Z) lateral extent — detects twin-tails / A-line flare
        lower_sel = ys >= int(c_px_y)
        if int(np.sum(lower_sel)) > 20:
            lx = rel_x_m[lower_sel]
            lower_span_neg = max(0.02, float(-np.percentile(lx, 1.0)))
            lower_span_pos = max(0.02, float(np.percentile(lx, 99.0)))
        else:
            lower_span_neg, lower_span_pos = span_neg, span_pos

        # Sample n_cols across [-1.05*rx, +1.05*rx]
        col_z_bot: List[float] = []
        col_clipped: List[bool] = []
        u_vals = np.linspace(-1.05, 1.05, n_cols)
        for u in u_vals:
            px_c = int(round(c_px_x + (u * r[0]) * ppm))
            x0 = max(0, px_c - 4)
            x1 = min(W, px_c + 5)
            sub = m[:, x0:x1]
            sub_y = np.where(sub)[0]
            clipped = bool(np.any(sub[-3:, :]))
            col_clipped.append(clipped)
            if len(sub_y) > 0:
                if vname == "front_0deg" and abs(u) <= 0.78:
                    # Forehead bangs: first contiguous top-down run above lower-face gap
                    row_has = np.any(sub, axis=1)
                    ry = np.where(row_has)[0]
                    gaps = np.where(np.diff(ry) > 4)[0]
                    bot_px = float(ry[gaps[0]]) if len(gaps) > 0 else float(np.percentile(ry, 95))
                    z_b = cc[2] + (0.5 * H - bot_px) / ppm
                    col_z_bot.append(float(z_b))
                else:
                    bot_px = float(np.percentile(sub_y, 98.5))
                    z_b = cc[2] + (0.5 * H - bot_px) / ppm - (0.090 if clipped else 0.0)
                    col_z_bot.append(float(z_b))
            else:
                col_z_bot.append(float(c[2]))

        return {
            "top_z": float(top_z),
            "bot_z": float(bot_z - (0.09 if bottom_clipped else 0.0)),
            "span_neg": float(span_neg),
            "span_pos": float(span_pos),
            "lower_span_neg": float(lower_span_neg),
            "lower_span_pos": float(lower_span_pos),
            "col_z_bot": col_z_bot,
            "col_clipped": col_clipped,
            "bottom_clipped": bottom_clipped,
        }

    pf = _mask_profile("front_0deg", n_cols=7)
    pb = _mask_profile("back_180deg", n_cols=7)
    pl = _mask_profile("left_90deg", n_cols=5)
    pr = _mask_profile("right_270deg", n_cols=5)

    crown_lift_mm = float(np.clip((max(pf["top_z"], pb["top_z"], pl["top_z"], pr["top_z"]) - (c[2] + r[2])) * 1000.0, 6.0, 26.0))
    back_drop_mm = float(np.clip(_z_to_dome_arc_mm(pb["bot_z"], 70.0), 145.0, 480.0))
    side_drop_mm = float(np.clip(_z_to_dome_arc_mm(0.5 * (pl["bot_z"] + pr["bot_z"]), 68.0), 130.0, 440.0))

    front_lat_l_mm = float(np.clip((max(pf["span_pos"], pb["span_neg"]) - r[0]) * 1000.0, 6.0, 130.0))
    front_lat_r_mm = float(np.clip((max(pf["span_neg"], pb["span_pos"]) - r[0]) * 1000.0, 6.0, 130.0))
    lower_lat_mm = float(
        np.clip(
            (0.5 * (max(pf["lower_span_pos"], pb["lower_span_neg"]) + max(pf["lower_span_neg"], pb["lower_span_pos"])) - r[0]) * 1000.0,
            6.0,
            140.0,
        )
    )

    front_loft_mm = float(np.clip((0.5 * (pl["span_neg"] + pr["span_pos"]) - r[1]) * 1000.0, 6.0, 32.0))
    back_depth_mm = float(np.clip((0.5 * (pl["span_pos"] + pr["span_neg"]) - r[1]) * 1000.0, 10.0, 85.0))
    back_lower_depth_mm = float(np.clip((0.5 * (pl["lower_span_pos"] + pr["lower_span_neg"]) - r[1]) * 1000.0, 6.0, 95.0))

    has_twintails = bool(lower_lat_mm > 52.0 or max(front_lat_l_mm, front_lat_r_mm) > 62.0)

    if has_twintails:
        archetype = "twintails"
    elif back_drop_mm < 225.0:
        archetype = "short_bob"
    elif back_drop_mm > 305.0 or pb["bottom_clipped"]:
        archetype = "long_straight"
    else:
        archetype = "medium_layered"

    # Exact crown-to-bangs-hem geodesic arc lengths (5 columns: char right -> char left)
    bangs_len_mm = [float(np.clip(_z_to_dome_arc_mm(zb, 72.0), 80.0, 215.0)) for zb in pf["col_z_bot"][1:6]]
    # Back curtain exact geodesic arc lengths (5 columns: char left -> char right)
    back_lens_mm = [float(np.clip(_z_to_dome_arc_mm(zb, 69.0), 140.0, 480.0)) for zb in pb["col_z_bot"][1:6]]
    # Side lengths
    side_r_len = float(np.clip(max(_z_to_dome_arc_mm(pf["col_z_bot"][0], 68.0), 0.88 * side_drop_mm), 135.0, 430.0))
    side_l_len = float(np.clip(max(_z_to_dome_arc_mm(pf["col_z_bot"][-1], 68.0), 0.88 * side_drop_mm), 135.0, 430.0))

    return {
        "archetype": archetype,
        "has_twintails": has_twintails,
        "crown_lift_mm": crown_lift_mm,
        "back_drop_mm": back_drop_mm,
        "side_drop_mm": side_drop_mm,
        "front_lat_l_mm": front_lat_l_mm,
        "front_lat_r_mm": front_lat_r_mm,
        "lower_lat_mm": lower_lat_mm,
        "front_loft_mm": front_loft_mm,
        "back_depth_mm": back_depth_mm,
        "back_lower_depth_mm": back_lower_depth_mm,
        "bangs_len_mm": bangs_len_mm,
        "back_lens_mm": back_lens_mm,
        "side_lens_mm": [side_r_len, side_l_len],
        "bottom_clipped": bool(pf["bottom_clipped"] or pb["bottom_clipped"] or pl["bottom_clipped"]),
    }


# ---------------------------------------------------------------------------
# Offline Top-Down Semantic Artist Baseline (ZERO Point-Cloud Fitting!)
# ---------------------------------------------------------------------------
class HeuristicBlueprintSearchPolicy(BaseHairPolicy):
    """Deterministic Top-Down Semantic Authoring Baseline driving `HairCraftEnv` via DSL verbs.

    Executes the exact 4-stage artist workflow:
      Stage 0: set_blueprint
      Stage 1: set_base_volume + 13..15 sculpted Macro clumps (bangs + side framing + back + optional twin-tails)
               + monotonic diagnostic-guided refinement (edit_clump / rollback) -> advance_stage("primary")
      Stage 2: split_clump on wide macro blocks -> 23..29 crisp layered clumps + bangs/framing refinement
               -> advance_stage("detail")
      Stage 3: add_wisp (5 silhouette wisps) + set_normal_proxy -> advance_stage("done")
    """

    name = "topdown_semantic_baseline_v3"

    def __init__(self, refine_rounds_macro: int = 12, refine_rounds_primary: int = 10) -> None:
        self.refine_rounds_macro = int(refine_rounds_macro)
        self.refine_rounds_primary = int(refine_rounds_primary)
        self._queue: List[ToolAction] = []
        self._phase: str = "init"
        self._bp: Dict[str, Any] = {}
        self._probe_active: bool = False
        self._prev_reward: float = -1.0
        self._probe_idx: int = 0
        self._probe_specs: List[Tuple[str, Dict[str, Any]]] = []
        self._macro_extra_done: bool = False

    def on_reset(self, obs: Dict[str, Any], views_obs: Dict[str, Dict[str, Any]]) -> None:
        skull = SkullFrame.from_dict(obs["program"]["skull"])
        self._bp = _analyze_2d_hair_blueprint(skull, views_obs)
        self._queue = []
        self._phase = "macro_build"
        self._probe_active = False
        self._prev_reward = -1.0
        self._probe_idx = 0
        self._probe_specs = []
        self._macro_extra_done = False

        bp = self._bp
        crown = bp["crown_lift_mm"]
        loft_front = float(np.clip(bp["front_loft_mm"] * 0.65, 7.0, 20.0))
        loft_back = float(np.clip(max(crown * 0.85, bp["back_depth_mm"] * 0.38), 10.0, 26.0))
        flare_side_l = float(np.clip(bp["front_lat_l_mm"] * 0.50, 5.0, 48.0))
        flare_side_r = float(np.clip(bp["front_lat_r_mm"] * 0.50, 5.0, 48.0))
        flare_back = float(np.clip(bp["back_lower_depth_mm"] * 0.48, 6.0, 55.0))
        bangs_l = bp["bangs_len_mm"]
        back_l = bp["back_lens_mm"]
        side_r_len, side_l_len = bp["side_lens_mm"]
        is_bob = bp["archetype"] == "short_bob"

        target_zones = ["bangs", "side_L", "side_R", "back"]
        if bp["has_twintails"]:
            target_zones.extend(["tail_L", "tail_R"])

        # Stage 0: Blueprint
        self._queue.append(
            ToolAction(
                verb="set_blueprint",
                params={
                    "archetype": bp["archetype"],
                    "parting_type": "center",
                    "parting_az_deg": 0.0,
                    "parting_el_deg": 78.0,
                    "target_zones": target_zones,
                    "excluded_props": ["hairpins", "headbands", "ears"],
                    "notes": (
                        f"2D-inferred {bp['archetype']} (back={bp['back_drop_mm']:.0f}mm, "
                        f"crown={crown:.0f}mm, latL={bp['front_lat_l_mm']:.0f}mm, depth={bp['back_depth_mm']:.0f}mm)"
                    ),
                },
                rationale="Stage 0: Establish hairstyle archetype and parting from 2D silhouette.",
            )
        )

        # Stage 1: Base Volume (inner anti-baldness cap, kept well under 38% area share)
        self._queue.append(
            ToolAction(
                verb="set_base_volume",
                params={
                    "enabled": True,
                    "puff_mm": float(np.clip(crown * 0.40, 4.0, 11.0)),
                    "crown_lift_mm": float(np.clip(crown * 0.62, 5.0, 15.0)),
                    "hem_el_front_deg": 42.0,
                    "hem_el_side_deg": 12.0,
                    "hem_el_back_deg": -16.0,
                },
                rationale="Stage 1: Build smooth inner scalp volume cap to prevent bald gaps.",
            )
        )

        # Front Bangs (3 bold interlocking Macro locks -> later split into 5+ sculpted bangs locks in Primary)
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Bangs_C1",
                    "zone": "bangs",
                    "root_az_deg": 0.0,
                    "root_el_deg": 72.0,
                    "length_mm": bangs_l[2],
                    "sweep_deg": 0.0,
                    "loft_mm": loft_front,
                    "flare_mm": 2.0,
                    "curl_end": -0.20,
                    "profile": "diamond_ridge",
                    "width_mm": 44.0,
                    "thickness_mm": 12.0,
                    "layer_rank": "outer",
                    "z_bias_mm": 0.5,
                },
                rationale="Stage 1 Macro: Center primary bangs lock with crisp anime highlight ridge.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Bangs_L1",
                    "zone": "bangs",
                    "root_az_deg": 24.0,
                    "root_el_deg": 71.0,
                    "length_mm": bangs_l[3],
                    "sweep_deg": 5.0,
                    "loft_mm": loft_front * 0.96,
                    "flare_mm": 3.0,
                    "curl_end": -0.18,
                    "profile": "m_ridge",
                    "width_mm": 48.0,
                    "thickness_mm": 12.0,
                    "layer_rank": "mid",
                    "z_bias_mm": 1.0,
                },
                rationale="Stage 1 Macro: Left inner bangs block.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="mirror_clump",
                params={
                    "source_id": "Bangs_L1",
                    "target_id": "Bangs_R1",
                    "asym_length_delta_mm": float(bangs_l[1] - bangs_l[3]),
                    "asym_sweep_delta_deg": -2.0,
                },
                rationale="Stage 1 Macro: Mirror right inner bangs block with natural asymmetry.",
            )
        )

        # Cheek-framing side locks (Side_L1/R1, Side_L2/R2)
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Side_L1",
                    "zone": "side_L",
                    "root_az_deg": 52.0,
                    "root_el_deg": 68.0,
                    "length_mm": float(np.clip(side_l_len * 0.88, 115.0, 380.0)),
                    "sweep_deg": 5.0,
                    "mid_bow_deg": 4.0,
                    "loft_mm": loft_front * 1.02,
                    "flare_mm": min(34.0, flare_side_l * 0.55),
                    "curl_end": -0.28 if is_bob else 0.08,
                    "profile": "crescent_arch",
                    "width_mm": 46.0,
                    "thickness_mm": 14.0,
                    "layer_rank": "outer",
                    "z_bias_mm": 0.0,
                },
                rationale="Stage 1 Macro: Left cheek-framing side lock (横髪).",
            )
        )
        self._queue.append(
            ToolAction(
                verb="mirror_clump",
                params={
                    "source_id": "Side_L1",
                    "target_id": "Side_R1",
                    "asym_length_delta_mm": float((side_r_len - side_l_len) * 0.88),
                    "asym_sweep_delta_deg": 0.0,
                },
                rationale="Stage 1 Macro: Mirror right cheek-framing side lock.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Side_L2",
                    "zone": "side_L",
                    "root_az_deg": 92.0,
                    "root_el_deg": 66.0,
                    "length_mm": float(np.clip(max(side_l_len, bp["side_drop_mm"] * 0.98), 135.0, 440.0)),
                    "sweep_deg": 10.0,
                    "loft_mm": loft_back * 0.90,
                    "flare_mm": flare_side_l * 0.90,
                    "curl_end": -0.20 if is_bob else 0.18,
                    "profile": "thick_prism",
                    "width_mm": 56.0,
                    "thickness_mm": 17.0,
                    "layer_rank": "mid",
                    "z_bias_mm": 0.5,
                },
                rationale="Stage 1 Macro: Left ear-behind volume drape.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="mirror_clump",
                params={
                    "source_id": "Side_L2",
                    "target_id": "Side_R2",
                    "asym_length_delta_mm": float(side_r_len - side_l_len) * 0.5,
                    "asym_sweep_delta_deg": 0.0,
                },
                rationale="Stage 1 Macro: Mirror right ear-behind volume drape.",
            )
        )

        # Back Hair Primary Mass (5 bold thick_prism / m_ridge clumps covering rear 115..180 deg)
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Back_L1",
                    "zone": "back",
                    "root_az_deg": 124.0,
                    "root_el_deg": 67.0,
                    "length_mm": back_l[0],
                    "sweep_deg": 4.0,
                    "loft_mm": loft_back,
                    "flare_mm": flare_back * 0.92,
                    "curl_end": -0.18 if is_bob else 0.18,
                    "profile": "thick_prism",
                    "width_mm": 60.0,
                    "thickness_mm": 19.0,
                    "layer_rank": "mid",
                    "z_bias_mm": 1.0,
                },
                rationale="Stage 1 Macro: Left-rear primary volume lock.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="mirror_clump",
                params={
                    "source_id": "Back_L1",
                    "target_id": "Back_R1",
                    "asym_length_delta_mm": float(back_l[4] - back_l[0]),
                    "asym_sweep_delta_deg": 0.0,
                },
                rationale="Stage 1 Macro: Mirror right-rear primary volume lock.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Back_L2",
                    "zone": "back",
                    "root_az_deg": 153.0,
                    "root_el_deg": 68.0,
                    "length_mm": back_l[1],
                    "sweep_deg": 2.0,
                    "loft_mm": loft_back * 1.02,
                    "flare_mm": flare_back * 1.00,
                    "curl_end": -0.14 if is_bob else 0.15,
                    "profile": "thick_prism",
                    "width_mm": 60.0,
                    "thickness_mm": 19.0,
                    "layer_rank": "inner",
                    "z_bias_mm": 2.0,
                },
                rationale="Stage 1 Macro: Left-center back curtain block.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="mirror_clump",
                params={
                    "source_id": "Back_L2",
                    "target_id": "Back_R2",
                    "asym_length_delta_mm": float(back_l[3] - back_l[1]),
                    "asym_sweep_delta_deg": 0.0,
                },
                rationale="Stage 1 Macro: Mirror right-center back curtain block.",
            )
        )
        self._queue.append(
            ToolAction(
                verb="add_clump",
                params={
                    "id": "Back_C1",
                    "zone": "back",
                    "root_az_deg": 180.0,
                    "root_el_deg": 70.0,
                    "length_mm": back_l[2],
                    "sweep_deg": 0.0,
                    "loft_mm": loft_back * 1.05,
                    "flare_mm": flare_back * 1.02,
                    "curl_end": -0.14 if is_bob else 0.15,
                    "profile": "m_ridge",
                    "width_mm": 62.0,
                    "thickness_mm": 19.0,
                    "layer_rank": "outer",
                    "z_bias_mm": 0.5,
                },
                rationale="Stage 1 Macro: Center back silhouette keystone lock.",
            )
        )

        # Optional Twin-Tails / Wide Lateral Lobes inferred purely from 2D silhouette extent
        if bp["has_twintails"]:
            tail_flare = float(np.clip(bp["lower_lat_mm"] * 0.92, 38.0, 92.0))
            tail_len = float(np.clip(max(bp["back_drop_mm"], bp["side_drop_mm"]) * 1.05, 240.0, 480.0))
            self._queue.append(
                ToolAction(
                    verb="add_clump",
                    params={
                        "id": "Tail_L1",
                        "zone": "tail_L",
                        "root_az_deg": 108.0,
                        "root_el_deg": 42.0,
                        "length_mm": tail_len,
                        "sweep_deg": -10.0,
                        "mid_bow_deg": -14.0,
                        "loft_mm": float(np.clip(bp["front_lat_l_mm"] * 0.60, 24.0, 56.0)),
                        "flare_mm": tail_flare,
                        "curl_end": 0.35,
                        "profile": "thick_prism",
                        "width_mm": 64.0,
                        "thickness_mm": 22.0,
                        "layer_rank": "outer",
                        "z_bias_mm": 3.0,
                    },
                    rationale="Stage 1 Macro: Left sculpted twin-tail / lateral flare volume from 2D silhouette.",
                )
            )
            self._queue.append(
                ToolAction(
                    verb="mirror_clump",
                    params={
                        "source_id": "Tail_L1",
                        "target_id": "Tail_R1",
                        "asym_length_delta_mm": 0.0,
                        "asym_sweep_delta_deg": 0.0,
                    },
                    rationale="Stage 1 Macro: Mirror right sculpted twin-tail / lateral flare volume.",
                )
            )

    def _build_macro_probes(self, prog: HairCraftProgram) -> List[Tuple[str, Dict[str, Any]]]:
        probes: List[Tuple[str, Dict[str, Any]]] = []
        # Broad silhouette-fitting macro coordinate probes (length, width, flare, loft)
        keys = ["Tail_L1", "Tail_R1", "Back_C1", "Back_L1", "Back_R1", "Side_L2", "Side_R2", "Side_L1", "Side_R1", "Bangs_C1", "Bangs_L1", "Bangs_R1"]
        for cid in keys:
            if prog.get_clump(cid) is not None:
                if cid.startswith("Bangs"):
                    probes.append((cid, {"delta_length_mm": 18.0, "delta_width_mm": 6.0}))
                    probes.append((cid, {"delta_length_mm": -16.0}))
                elif cid.startswith("Tail"):
                    probes.append((cid, {"delta_flare_mm": 18.0, "delta_width_mm": 12.0, "delta_length_mm": 30.0}))
                    probes.append((cid, {"delta_flare_mm": -14.0, "delta_loft_mm": 12.0}))
                else:
                    probes.append((cid, {"delta_length_mm": 28.0, "delta_flare_mm": 12.0, "delta_width_mm": 8.0}))
                    probes.append((cid, {"delta_length_mm": -22.0, "delta_flare_mm": -8.0}))
        return probes[: self.refine_rounds_macro]

    def _build_macro_recovery_probes(self, prog: HairCraftProgram, diag: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Second-pass diagnostic-driven probes targeting whichever view has lowest IoU."""
        m = diag["metrics"]
        v_ious = {
            "front_0deg": m.get("front_iou", 0.5),
            "left_90deg": m.get("left_iou", 0.5),
            "right_270deg": m.get("right_iou", 0.5),
            "back_180deg": m.get("back_iou", 0.5),
        }
        worst_v = min(v_ious, key=lambda k: v_ious[k])
        probes: List[Tuple[str, Dict[str, Any]]] = []
        if worst_v == "front_0deg":
            targets = ["Side_L1", "Side_R1", "Bangs_L1", "Bangs_R1", "Bangs_C1", "Side_L2", "Side_R2"]
        elif worst_v in ("left_90deg", "right_270deg"):
            targets = ["Side_L2", "Side_R2", "Back_L1", "Back_R1", "Back_C1", "Back_L2", "Back_R2"]
        else:
            targets = ["Back_C1", "Back_L2", "Back_R2", "Back_L1", "Back_R1", "Tail_L1", "Tail_R1"]

        for cid in targets:
            if prog.get_clump(cid) is not None:
                probes.append((cid, {"delta_width_mm": 10.0, "delta_loft_mm": 6.0}))
                probes.append((cid, {"delta_flare_mm": 14.0, "delta_curl_end": 0.12}))
        return probes[:8]

    def _build_primary_probes(self, prog: HairCraftProgram) -> List[Tuple[str, Dict[str, Any]]]:
        probes: List[Tuple[str, Dict[str, Any]]] = []
        for c in prog.clumps:
            if c.zone == "bangs":
                probes.append((c.id, {"delta_length_mm": 12.0}))
                probes.append((c.id, {"delta_length_mm": -12.0}))
            elif c.zone in ("side_L", "side_R"):
                probes.append((c.id, {"delta_flare_mm": 8.0, "delta_length_mm": 16.0}))
        return probes[: self.refine_rounds_primary]

    def select_action(self, obs: Dict[str, Any]) -> ToolAction:
        prog = HairCraftProgram.from_dict(obs["program"])
        diag = obs["diagnostic"]
        cur_reward = float(diag["reward"])

        # 1. Monotonic rollback check if we just probed an edit
        if self._probe_active:
            self._probe_active = False
            if cur_reward < self._prev_reward - 1e-4:
                return ToolAction(verb="rollback", params={"steps": 1}, rationale="Monotonic RSI rollback: probe lowered 2D/3D reward.")
            self._prev_reward = cur_reward

        # 2. Drain queued deterministic authoring commands
        if self._queue:
            return self._queue.pop(0)

        # 3. Phase machine transitions
        if self._phase == "macro_build":
            self._phase = "macro_refine"
            self._prev_reward = cur_reward
            self._probe_specs = self._build_macro_probes(prog)
            self._probe_idx = 0

        if self._phase == "macro_refine":
            if self._probe_idx < len(self._probe_specs):
                cid, delta = self._probe_specs[self._probe_idx]
                self._probe_idx += 1
                if prog.get_clump(cid) is not None:
                    self._prev_reward = cur_reward
                    self._probe_active = True
                    return ToolAction(verb="edit_clump", params={"id": cid, **delta}, rationale=f"Macro silhouette refinement probe on {cid}.")

            # Check blocking helmet clump before advancing (keeping clump count <= 18 in macro)
            for iss in diag["issues"]:
                if iss["code"] == "MONOLITHIC_HELMET_CLUMP" and prog.get_clump(iss["object"]) is not None and len(prog.clumps) <= 16:
                    return ToolAction(
                        verb="split_clump",
                        params={"source_id": iss["object"], "n_splits": 2, "gap_ratio": 0.14, "z_stagger_mm": 2.5},
                        rationale=f"Fix blocking monolithic clump '{iss['object']}' while staying within macro bounds.",
                    )

            if diag["stage_ready_to_advance"]:
                self._phase = "primary_split"
                return ToolAction(verb="advance_stage", params={"target_stage": "primary"}, rationale="Macro silhouette gates passed; enter Primary Sculpt stage.")

            # One targeted recovery probe wave in macro stage before attempting advance again
            if not self._macro_extra_done:
                self._macro_extra_done = True
                self._probe_specs = self._build_macro_recovery_probes(prog, diag)
                self._probe_idx = 0
                if self._probe_specs:
                    cid, delta = self._probe_specs[self._probe_idx]
                    self._probe_idx += 1
                    self._prev_reward = cur_reward
                    self._probe_active = True
                    return ToolAction(verb="edit_clump", params={"id": cid, **delta}, rationale=f"Targeted worst-view macro recovery on {cid}.")

            # If still blocked on macro silhouette, enable normal proxy and finish cleanly (no invalid macro split!)
            self._phase = "finish"
            return ToolAction(
                verb="set_normal_proxy",
                params={"proxy_mode": "spherical_head", "blend_weight": 0.65, "center_offset_z_mm": -10.0},
                rationale="Macro silhouette below threshold; enable smooth normal proxy and halt cleanly.",
            )

        if self._phase == "primary_split":
            # Only split after entering primary stage (23..29 crisp layered artist clumps)
            split_targets = [
                ("Bangs_L1", 2, 0.14, 2.2),
                ("Bangs_R1", 2, 0.14, 2.2),
                ("Back_C1", 3, 0.10, 2.8),
                ("Back_L1", 2, 0.12, 2.5),
                ("Back_R1", 2, 0.12, 2.5),
                ("Side_L2", 2, 0.12, 2.5),
                ("Side_R2", 2, 0.12, 2.5),
            ]
            if prog.get_clump("Tail_L1") is not None:
                split_targets.extend([("Tail_L1", 2, 0.12, 3.0), ("Tail_R1", 2, 0.12, 3.0)])
            for sid, nsp, gap, zst in split_targets:
                if prog.get_clump(sid) is not None:
                    self._queue.append(
                        ToolAction(
                            verb="split_clump",
                            params={"source_id": sid, "n_splits": nsp, "gap_ratio": gap, "z_stagger_mm": zst},
                            rationale=f"Primary Sculpt: Split wide macro block '{sid}' into {nsp} staggered sculpted locks.",
                        )
                    )
            self._phase = "primary_refine"
            self._prev_reward = cur_reward
            self._probe_specs = []
            self._probe_idx = 0
            if self._queue:
                return self._queue.pop(0)

        if self._phase == "primary_refine":
            if not self._probe_specs and self._probe_idx == 0:
                self._probe_specs = self._build_primary_probes(prog)
                self._prev_reward = cur_reward
            if self._probe_idx < len(self._probe_specs):
                cid, delta = self._probe_specs[self._probe_idx]
                self._probe_idx += 1
                if prog.get_clump(cid) is not None:
                    self._prev_reward = cur_reward
                    self._probe_active = True
                    return ToolAction(verb="edit_clump", params={"id": cid, **delta}, rationale=f"Primary bangs/framing refinement on {cid}.")
            self._phase = "detail_stage"
            if prog.stage == "primary" and diag["stage_ready_to_advance"]:
                return ToolAction(verb="advance_stage", params={"target_stage": "detail"}, rationale="Primary gates passed; enter Detail & Normal Proxy stage.")

        if self._phase == "detail_stage":
            if prog.stage == "macro":
                self._phase = "finish"
                return ToolAction(
                    verb="set_normal_proxy",
                    params={"proxy_mode": "spherical_head", "blend_weight": 0.65, "center_offset_z_mm": -10.0},
                    rationale="Enable spherical normal proxy transfer for cel shading.",
                )
            wisp_specs = [
                ("Wisp_BangsL", "Bangs_L1_a", "L", 0.85, 8.0, 6.5),
                ("Wisp_BangsR", "Bangs_R1_a", "R", 0.85, -8.0, 6.5),
                ("Wisp_SideL", "Side_L1", "L", 0.82, 12.0, 7.0),
                ("Wisp_SideR", "Side_R1", "R", 0.82, -12.0, 7.0),
                ("Wisp_Crown", "Bangs_C1", "TOP", 0.45, 16.0, 6.0),
            ]
            for wid, pid, side, lrat, flare, wmm in wisp_specs:
                if prog.get_clump(wid) is None and prog.get_clump(pid) is not None:
                    self._queue.append(
                        ToolAction(
                            verb="add_wisp",
                            params={
                                "id": wid,
                                "parent_id": pid,
                                "side": side,
                                "length_ratio": lrat,
                                "flare_deg": flare,
                                "width_mm": wmm,
                            },
                            rationale=f"Stage 3 Detail: Add silhouette-breaking fine wisp '{wid}'.",
                        )
                    )
            self._queue.append(
                ToolAction(
                    verb="set_normal_proxy",
                    params={"proxy_mode": "spherical_head", "blend_weight": 0.65, "center_offset_z_mm": -10.0},
                    rationale="Stage 3 Detail: Apply artist smooth normal proxy transfer (blend=0.65).",
                )
            )
            self._phase = "finish"
            if self._queue:
                return self._queue.pop(0)

        # Final stage advance
        if prog.stage != "done":
            if diag["stage_ready_to_advance"]:
                nxt = "done" if prog.stage == "detail" else ("detail" if prog.stage == "primary" else "primary")
                return ToolAction(verb="advance_stage", params={"target_stage": nxt}, rationale="All gates satisfied; advance.")
        return ToolAction(verb="set_normal_proxy", params={"proxy_mode": "spherical_head", "blend_weight": 0.65}, rationale="Finalize.")
