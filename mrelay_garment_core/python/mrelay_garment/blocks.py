"""P1 Parametric Pattern Drafting Blocks, Darts, Pleats, Grading, Wearability Gate & Benchmarks.

Zero per-vertex physics loops — generates clean 2D `PanelSpecV2` + `SeamSpecV2` + `ElasticSpec`
JSON payloads matching Rust `garment-ir` serde types verbatim.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BodyMeasurements:
    """Standard anthropometric measurements in meters."""

    bust: float = 0.88
    waist: float = 0.68
    hip: float = 0.94
    shoulder_width: float = 0.40
    back_length: float = 0.40
    front_length: float = 0.42
    waist_height: float = 1.03
    hip_depth: float = 0.20
    crotch_depth: float = 0.27
    inseam: float = 0.76
    arm_length: float = 0.56
    upper_arm: float = 0.28
    elbow: float = 0.25
    wrist: float = 0.16
    neck: float = 0.36
    head: float = 0.55
    height: float = 1.68


DRAFTING_PROFILES: dict[str, dict[str, Any]] = {
    "womens_bunka": {
        "bust_ease": 0.08,
        "waist_ease": 0.04,
        "hip_ease": 0.06,
        "sleeve_ease": 0.05,
        "armhole_depth_ratio": 0.25,
        "crotch_ease": 0.025,
        "default_body": BodyMeasurements(),
    },
    "mens": {
        "bust_ease": 0.12,
        "waist_ease": 0.06,
        "hip_ease": 0.08,
        "sleeve_ease": 0.07,
        "armhole_depth_ratio": 0.27,
        "crotch_ease": 0.035,
        "default_body": BodyMeasurements(
            bust=1.00,
            waist=0.84,
            hip=0.98,
            shoulder_width=0.46,
            back_length=0.44,
            front_length=0.45,
            waist_height=1.08,
            hip_depth=0.21,
            crotch_depth=0.29,
            inseam=0.81,
            arm_length=0.62,
            upper_arm=0.33,
            elbow=0.28,
            wrist=0.18,
            neck=0.40,
            head=0.58,
            height=1.78,
        ),
    },
    "knit_negative_ease": {
        "bust_ease": -0.04,
        "waist_ease": -0.03,
        "hip_ease": -0.04,
        "sleeve_ease": -0.02,
        "armhole_depth_ratio": 0.23,
        "crotch_ease": 0.005,
        "default_body": BodyMeasurements(),
    },
    "stylized_anime": {
        "bust_ease": 0.07,
        "waist_ease": 0.025,
        "hip_ease": 0.07,
        "sleeve_ease": 0.06,
        "armhole_depth_ratio": 0.24,
        "crotch_ease": 0.02,
        "default_body": BodyMeasurements(
            bust=0.90,
            waist=0.59,
            hip=0.94,
            shoulder_width=0.37,
            back_length=0.36,
            front_length=0.40,
            waist_height=1.07,
            hip_depth=0.21,
            crotch_depth=0.26,
            inseam=0.80,
            arm_length=0.50,
            upper_arm=0.26,
            elbow=0.22,
            wrist=0.145,
            neck=0.33,
            head=0.54,
            height=1.66,
        ),
    },
}

SIZE_GRADE_SCALE: dict[str, dict[str, float]] = {
    "XS": {"circumference": 0.88, "length": 0.94},
    "S": {"circumference": 0.94, "length": 0.97},
    "M": {"circumference": 1.00, "length": 1.00},
    "L": {"circumference": 1.07, "length": 1.03},
    "XL": {"circumference": 1.15, "length": 1.06},
}


def get_profile(profile: str = "womens_bunka") -> dict[str, Any]:
    if profile not in DRAFTING_PROFILES:
        raise ValueError(
            f"Unknown drafting profile '{profile}'. Available: {sorted(DRAFTING_PROFILES)}"
        )
    return DRAFTING_PROFILES[profile]


def add_internal_dart(
    panel: dict[str, Any],
    center_xy: tuple[float, float],
    length_m: float,
    width_m: float,
    dart_id: str = "fisheye_dart",
) -> dict[str, Any]:
    """Insert a fish-eye internal waist/bodice dart (two stitch legs + central fold crease)."""
    if length_m <= 0.01 or width_m <= 0.002:
        raise ValueError("Internal dart requires length_m > 0.01 and width_m > 0.002")
    cx, cy = center_xy
    half_l = 0.5 * length_m
    half_w = 0.5 * width_m
    top = [round(cx, 5), round(cy + half_l, 5)]
    bot = [round(cx, 5), round(cy - half_l, 5)]
    left_mid = [round(cx - half_w, 5), round(cy, 5)]
    right_mid = [round(cx + half_w, 5), round(cy, 5)]

    panel.setdefault("internal_lines", []).extend(
        [
            {
                "id": f"{dart_id}_left",
                "points_2d": [bot, left_mid, top],
                "fold_angle_deg": 180.0,
                "fold_strength": 0.0,
            },
            {
                "id": f"{dart_id}_right",
                "points_2d": [bot, right_mid, top],
                "fold_angle_deg": 180.0,
                "fold_strength": 0.0,
            },
            {
                "id": f"{dart_id}_crease",
                "points_2d": [bot, top],
                "fold_angle_deg": 0.0,
                "fold_strength": 75.0,
            },
        ]
    )
    return panel


def draft_bodice_front(
    panel_id: str = "bodice_front",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "cotton_poplin",
    layer: int = 0,
    particle_distance_mm: float = 20.0,
    include_fisheye_dart: bool = True,
    bv_group: str = "torso",
    theta_deg: float = 0.0,
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    half_w = 0.25 * (b.bust + prof["bust_ease"])
    waist_hw = 0.25 * (b.waist + prof["waist_ease"])
    len_y = b.front_length
    armhole_y = len_y * (1.0 - prof["armhole_depth_ratio"])
    neck_w = b.neck * 0.20
    neck_drop = b.neck * 0.18
    sh_drop = 0.032

    pts = [
        [-waist_hw, 0.0],
        [waist_hw, 0.0],
        [half_w, armhole_y],
        [b.shoulder_width * 0.5, len_y - sh_drop],
        [neck_w, len_y],
        [0.0, len_y - neck_drop],
        [-neck_w, len_y],
        [-b.shoulder_width * 0.5, len_y - sh_drop],
        [-half_w, armhole_y],
    ]
    panel: dict[str, Any] = {
        "id": panel_id,
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "waist", "vertex_indices": [0, 1]},
            {"name": "side_right", "vertex_indices": [1, 2]},
            {"name": "armhole_right", "vertex_indices": [2, 3]},
            {"name": "shoulder_right", "vertex_indices": [3, 4]},
            {"name": "neckline", "vertex_indices": [4, 5, 6]},
            {"name": "shoulder_left", "vertex_indices": [6, 7]},
            {"name": "armhole_left", "vertex_indices": [7, 8]},
            {"name": "side_left", "vertex_indices": [8, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv_group,
            "h_norm": 0.55,
            "theta_deg": theta_deg,
            "offset_mm": 8.0 + layer * 6.0,
            "curvature_ratio": 0.65,
        },
    }
    if include_fisheye_dart:
        add_internal_dart(panel, (half_w * 0.45, len_y * 0.36), len_y * 0.38, 0.022, "dart_right")
        add_internal_dart(panel, (-half_w * 0.45, len_y * 0.36), len_y * 0.38, 0.022, "dart_left")
    return panel


def draft_bodice_back(
    panel_id: str = "bodice_back",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "cotton_poplin",
    layer: int = 0,
    particle_distance_mm: float = 20.0,
    bv_group: str = "torso",
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    half_w = 0.25 * (b.bust + prof["bust_ease"])
    waist_hw = 0.25 * (b.waist + prof["waist_ease"])
    len_y = b.back_length
    armhole_y = len_y * (1.0 - prof["armhole_depth_ratio"])
    neck_w = b.neck * 0.20
    neck_drop = 0.022
    sh_drop = 0.026

    pts = [
        [-waist_hw, 0.0],
        [waist_hw, 0.0],
        [half_w, armhole_y],
        [b.shoulder_width * 0.5, len_y - sh_drop],
        [neck_w, len_y],
        [0.0, len_y - neck_drop],
        [-neck_w, len_y],
        [-b.shoulder_width * 0.5, len_y - sh_drop],
        [-half_w, armhole_y],
    ]
    return {
        "id": panel_id,
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "waist", "vertex_indices": [0, 1]},
            {"name": "side_left", "vertex_indices": [1, 2]},
            {"name": "armhole_left", "vertex_indices": [2, 3]},
            {"name": "shoulder_left", "vertex_indices": [3, 4]},
            {"name": "neckline", "vertex_indices": [4, 5, 6]},
            {"name": "shoulder_right", "vertex_indices": [6, 7]},
            {"name": "armhole_right", "vertex_indices": [7, 8]},
            {"name": "side_right", "vertex_indices": [8, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv_group,
            "h_norm": 0.55,
            "theta_deg": 180.0,
            "offset_mm": 8.0 + layer * 6.0,
            "curvature_ratio": 0.65,
        },
    }


def draft_trousers_front(
    side: str = "left",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "wool_melton",
    layer: int = 0,
    particle_distance_mm: float = 22.0,
    high_waist_rise_m: float = 0.03,
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    hip_q = 0.25 * (b.hip + prof["hip_ease"])
    waist_q = 0.25 * (b.waist + prof["waist_ease"]) + 0.02
    crotch_ext = hip_q * 0.22 + prof["crotch_ease"]
    outseam = b.crotch_depth + b.inseam + high_waist_rise_m
    crotch_y = b.inseam
    knee_y = b.inseam * 0.52
    ankle_w = max(0.09, hip_q * 0.42)
    knee_w = max(0.11, hip_q * 0.52)

    pts = [
        [-ankle_w, 0.0],
        [ankle_w, 0.0],
        [knee_w, knee_y],
        [hip_q * 0.55 + crotch_ext, crotch_y],
        [waist_q * 0.5, outseam],
        [-waist_q * 0.5, outseam],
        [-hip_q * 0.55, crotch_y],
        [-knee_w, knee_y],
    ]
    if side == "left":
        pts = [[-x, y] for x, y in reversed(pts)]

    bv = "leg_l" if side == "left" else "leg_r"
    panel: dict[str, Any] = {
        "id": f"trouser_front_{side}",
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "quad_aligned",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "outseam", "vertex_indices": [0, 1, 2, 3]},
            {"name": "waist", "vertex_indices": [3, 4]},
            {"name": "crotch_fly", "vertex_indices": [4, 5]},
            {"name": "inseam", "vertex_indices": [5, 6, 7]},
            {"name": "hem", "vertex_indices": [7, 0]},
        ]
        if side == "left"
        else [
            {"name": "hem", "vertex_indices": [0, 1]},
            {"name": "inseam", "vertex_indices": [1, 2, 3]},
            {"name": "crotch_fly", "vertex_indices": [3, 4]},
            {"name": "waist", "vertex_indices": [4, 5]},
            {"name": "outseam", "vertex_indices": [5, 6, 7, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [
            {
                "edge_or_line": "crotch_fly",
                "target_particle_distance_mm": max(10.0, particle_distance_mm * 0.65),
                "band_width_mm": 35.0,
            }
        ],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv,
            "h_norm": 0.50,
            "theta_deg": 0.0,
            "offset_mm": 10.0 + layer * 5.0,
            "curvature_ratio": 0.55,
        },
    }
    add_internal_dart(panel, (0.0, outseam - 0.09), 0.11, 0.018, f"waist_dart_front_{side}")
    return panel


def draft_trousers_back(
    side: str = "left",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "wool_melton",
    layer: int = 0,
    particle_distance_mm: float = 22.0,
    high_waist_rise_m: float = 0.03,
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    hip_q = 0.25 * (b.hip + prof["hip_ease"]) + 0.015
    waist_q = 0.25 * (b.waist + prof["waist_ease"]) + 0.025
    crotch_ext = hip_q * 0.36 + prof["crotch_ease"]
    outseam = b.crotch_depth + b.inseam + high_waist_rise_m + 0.025
    crotch_y = b.inseam
    knee_y = b.inseam * 0.52
    ankle_w = max(0.095, hip_q * 0.44)
    knee_w = max(0.115, hip_q * 0.54)

    pts = [
        [-ankle_w, 0.0],
        [ankle_w, 0.0],
        [knee_w, knee_y],
        [hip_q * 0.55 + crotch_ext, crotch_y],
        [waist_q * 0.5, outseam],
        [-waist_q * 0.5, outseam - 0.02],
        [-hip_q * 0.55, crotch_y],
        [-knee_w, knee_y],
    ]
    if side == "right":
        pts = [[-x, y] for x, y in reversed(pts)]

    bv = "leg_l" if side == "left" else "leg_r"
    panel: dict[str, Any] = {
        "id": f"trouser_back_{side}",
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "quad_aligned",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "hem", "vertex_indices": [0, 1]},
            {"name": "inseam", "vertex_indices": [1, 2, 3]},
            {"name": "crotch_seat", "vertex_indices": [3, 4]},
            {"name": "waist", "vertex_indices": [4, 5]},
            {"name": "outseam", "vertex_indices": [5, 6, 7, 0]},
        ]
        if side == "left"
        else [
            {"name": "outseam", "vertex_indices": [0, 1, 2, 3]},
            {"name": "waist", "vertex_indices": [3, 4]},
            {"name": "crotch_seat", "vertex_indices": [4, 5]},
            {"name": "inseam", "vertex_indices": [5, 6, 7]},
            {"name": "hem", "vertex_indices": [7, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv,
            "h_norm": 0.50,
            "theta_deg": 180.0,
            "offset_mm": 10.0 + layer * 5.0,
            "curvature_ratio": 0.55,
        },
    }
    add_internal_dart(panel, (0.0, outseam - 0.11), 0.13, 0.022, f"waist_dart_back_{side}")
    return panel


def draft_two_piece_jacket_sleeve(
    side: str = "left",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "wool_melton",
    layer: int = 1,
    particle_distance_mm: float = 20.0,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    arm_l = b.arm_length
    bicep = b.upper_arm + prof["sleeve_ease"] + 0.04
    wrist_c = b.wrist + 0.08
    cap_h = 0.145
    top_w = bicep * 0.62
    under_w = bicep * 0.38
    elbow_y = arm_l * 0.45

    bv = "arm_l" if side == "left" else "arm_r"

    top_pts = [
        [-wrist_c * 0.32, 0.0],
        [wrist_c * 0.32, 0.0],
        [top_w * 0.52, elbow_y],
        [top_w * 0.5, arm_l - cap_h],
        [0.0, arm_l],
        [-top_w * 0.5, arm_l - cap_h],
        [-top_w * 0.48, elbow_y],
    ]
    under_pts = [
        [-wrist_c * 0.18, 0.0],
        [wrist_c * 0.18, 0.0],
        [under_w * 0.5, elbow_y],
        [under_w * 0.5, arm_l - cap_h * 0.85],
        [-under_w * 0.5, arm_l - cap_h * 0.85],
        [-under_w * 0.5, elbow_y],
    ]

    top_panel = {
        "id": f"jacket_top_sleeve_{side}",
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in top_pts],
        "named_edges": [
            {"name": "cuff", "vertex_indices": [0, 1]},
            {"name": "elbow_back", "vertex_indices": [1, 2, 3]},
            {"name": "cap", "vertex_indices": [3, 4, 5]},
            {"name": "elbow_front", "vertex_indices": [5, 6, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv,
            "h_norm": 0.50,
            "theta_deg": 0.0,
            "offset_mm": 12.0 + layer * 6.0,
            "curvature_ratio": 0.60,
        },
    }
    under_panel = {
        "id": f"jacket_under_sleeve_{side}",
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in under_pts],
        "named_edges": [
            {"name": "cuff", "vertex_indices": [0, 1]},
            {"name": "elbow_front", "vertex_indices": [1, 2, 3]},
            {"name": "underarm_cap", "vertex_indices": [3, 4]},
            {"name": "elbow_back", "vertex_indices": [4, 5, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv,
            "h_norm": 0.50,
            "theta_deg": 180.0,
            "offset_mm": 12.0 + layer * 6.0,
            "curvature_ratio": 0.45,
        },
    }
    seams = [
        {
            "id": f"sleeve_front_seam_{side}",
            "side_m": [{"panel": top_panel["id"], "edge": "elbow_front", "t0": 0.0, "t1": 1.0}],
            "side_n": [{"panel": under_panel["id"], "edge": "elbow_front", "t0": 0.0, "t1": 1.0}],
            "reverse": "reversed",
            "anchors": [[0.5, 0.5]],
            "seam_type": "flat",
            "fold_angle_deg": 180.0,
            "fold_strength": 0.0,
            "weld": True,
            "add_bend_across_weld": True,
            "compliance": 1e-6,
        },
        {
            "id": f"sleeve_back_seam_{side}",
            "side_m": [{"panel": top_panel["id"], "edge": "elbow_back", "t0": 0.0, "t1": 1.0}],
            "side_n": [{"panel": under_panel["id"], "edge": "elbow_back", "t0": 0.0, "t1": 1.0}],
            "reverse": "reversed",
            "anchors": [[0.5, 0.5]],
            "seam_type": "flat",
            "fold_angle_deg": 180.0,
            "fold_strength": 0.0,
            "weld": True,
            "add_bend_across_weld": True,
            "compliance": 1e-6,
        },
    ]
    return top_panel, under_panel, seams


def draft_raglan_sleeve(
    side: str = "left",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "jersey_knit",
    layer: int = 0,
    particle_distance_mm: float = 20.0,
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    arm_l = b.arm_length + 0.12
    bicep = b.upper_arm + max(0.03, prof["sleeve_ease"])
    wrist_c = b.wrist + 0.05
    bv = "arm_l" if side == "left" else "arm_r"

    pts = [
        [-wrist_c * 0.5, 0.0],
        [wrist_c * 0.5, 0.0],
        [bicep * 0.52, arm_l - 0.18],
        [0.045, arm_l],
        [-0.045, arm_l],
        [-bicep * 0.52, arm_l - 0.18],
    ]
    return {
        "id": f"raglan_sleeve_{side}",
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "cuff", "vertex_indices": [0, 1]},
            {"name": "underarm_right", "vertex_indices": [1, 2]},
            {"name": "raglan_back", "vertex_indices": [2, 3]},
            {"name": "neckline", "vertex_indices": [3, 4]},
            {"name": "raglan_front", "vertex_indices": [4, 5]},
            {"name": "underarm_left", "vertex_indices": [5, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": bv,
            "h_norm": 0.50,
            "theta_deg": 0.0,
            "offset_mm": 12.0,
            "curvature_ratio": 0.85,
        },
    }


def draft_kimono_sleeve(
    panel_id: str = "kimono_front",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str = "silk_satin",
    layer: int = 0,
    particle_distance_mm: float = 22.0,
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    half_body = 0.25 * (b.bust + prof["bust_ease"] + 0.08)
    span = half_body + b.arm_length * 0.55
    len_y = b.front_length + 0.12
    sleeve_drop = 0.22

    pts = [
        [-half_body, 0.0],
        [half_body, 0.0],
        [half_body, len_y - sleeve_drop - 0.05],
        [span, len_y - sleeve_drop],
        [span, len_y - 0.03],
        [b.neck * 0.22, len_y],
        [-b.neck * 0.22, len_y],
        [-span, len_y - 0.03],
        [-span, len_y - sleeve_drop],
        [-half_body, len_y - sleeve_drop - 0.05],
    ]
    return {
        "id": panel_id,
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "hem", "vertex_indices": [0, 1]},
            {"name": "side_right", "vertex_indices": [1, 2, 3]},
            {"name": "cuff_right", "vertex_indices": [3, 4]},
            {"name": "shoulder_right", "vertex_indices": [4, 5]},
            {"name": "neckline", "vertex_indices": [5, 6]},
            {"name": "shoulder_left", "vertex_indices": [6, 7]},
            {"name": "cuff_left", "vertex_indices": [7, 8]},
            {"name": "side_left", "vertex_indices": [8, 9, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": "torso",
            "h_norm": 0.55,
            "theta_deg": 0.0,
            "offset_mm": 15.0,
            "curvature_ratio": 0.55,
        },
    }


def draft_collar(
    style: str = "lapel",
    panel_id: str | None = None,
    body: BodyMeasurements | None = None,
    fabric: str = "wool_melton",
    layer: int = 2,
    particle_distance_mm: float = 16.0,
) -> dict[str, Any]:
    """Draft 4 P1 collar architectures: `lapel`, `sailor`, `hood`, `shawl`."""
    b = body or BodyMeasurements()
    neck = b.neck + 0.04
    pid = panel_id or f"collar_{style}"
    internal_lines: list[dict[str, Any]] = []
    zones: list[dict[str, Any]] = []

    if style == "lapel":
        w = neck * 0.55
        h = 0.095
        pts = [[-w, 0.0], [w, 0.0], [w + 0.035, h], [w * 0.65, h + 0.015], [-w * 0.65, h + 0.015], [-w - 0.035, h]]
        internal_lines.append(
            {
                "id": f"{pid}_roll_line",
                "points_2d": [[-w, 0.03], [w, 0.03]],
                "fold_angle_deg": 25.0,
                "fold_strength": 85.0,
            }
        )
        zones.append(
            {
                "id": f"{pid}_interfacing",
                "kind": "bond",
                "polygon_2d": [[-w, 0.0], [w, 0.0], [w, h], [-w, h]],
                "stretch_scale": 1.6,
                "bend_scale": 3.0,
                "thickness_scale": 1.25,
            }
        )
    elif style == "sailor":
        w = neck * 0.62
        pts = [[-w * 0.95, 0.0], [w * 0.95, 0.0], [w * 0.95, 0.22], [-w * 0.95, 0.22]]
        internal_lines.append(
            {
                "id": f"{pid}_neck_roll",
                "points_2d": [[-w * 0.7, 0.17], [w * 0.7, 0.17]],
                "fold_angle_deg": 15.0,
                "fold_strength": 70.0,
            }
        )
    elif style == "hood":
        pts = [[0.0, 0.0], [0.24, 0.0], [0.27, 0.28], [0.16, 0.36], [-0.02, 0.32], [-0.02, 0.08]]
    elif style == "shawl":
        w = neck * 0.65
        pts = [[-w, 0.0], [w, 0.0], [w * 1.1, 0.06], [w * 0.7, 0.12], [-w * 0.7, 0.12], [-w * 1.1, 0.06]]
        internal_lines.append(
            {
                "id": f"{pid}_shawl_roll",
                "points_2d": [[-w * 0.85, 0.035], [w * 0.85, 0.035]],
                "fold_angle_deg": 35.0,
                "fold_strength": 75.0,
            }
        )
    else:
        raise ValueError(f"Unsupported collar style '{style}'. Expected lapel|sailor|hood|shawl.")

    return {
        "id": pid,
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "neck_attach", "vertex_indices": [0, 1]},
            {"name": "outer_edge", "vertex_indices": list(range(1, len(pts)))},
        ],
        "holes": [],
        "internal_lines": internal_lines,
        "zones": zones,
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": "neck",
            "h_norm": 0.40,
            "theta_deg": 180.0,
            "offset_mm": 14.0 + layer * 4.0,
            "curvature_ratio": 0.75,
        },
    }


def draft_pleated_skirt_panel(
    panel_id: str = "skirt_front",
    waist_span_m: float = 0.36,
    length_m: float = 0.44,
    pleat_type: str = "box",
    pleat_count: int = 4,
    pleat_depth_m: float = 0.03,
    fabric: str = "wool_melton",
    layer: int = 0,
    particle_distance_mm: float = 20.0,
    theta_deg: float = 0.0,
) -> dict[str, Any]:
    """Draft pleated skirt panel supporting `knife`, `box`, `inverted`, `accordion`, `sunburst`."""
    valid_types = {"knife", "box", "inverted", "accordion", "sunburst"}
    if pleat_type not in valid_types:
        raise ValueError(f"Unsupported pleat_type '{pleat_type}'. Expected one of {sorted(valid_types)}")
    if pleat_count < 1:
        raise ValueError("pleat_count must be >= 1")

    extra_w = pleat_count * pleat_depth_m * (2.0 if pleat_type in {"box", "inverted", "accordion"} else 1.2)
    top_w = waist_span_m + extra_w
    hem_w = top_w * (1.45 if pleat_type == "sunburst" else 1.05)

    pts = [
        [-hem_w * 0.5, 0.0],
        [hem_w * 0.5, 0.0],
        [top_w * 0.5, length_m],
        [-top_w * 0.5, length_m],
    ]
    internal_lines: list[dict[str, Any]] = []
    n_creases = pleat_count * 2
    for i in range(1, n_creases):
        u = i / n_creases
        x_top = -top_w * 0.5 + u * top_w
        x_bot = -hem_w * 0.5 + u * hem_w
        if pleat_type == "knife":
            ang = 15.0 if i % 2 == 1 else 345.0
        elif pleat_type == "box":
            ang = 10.0 if (i % 4) in (1, 2) else 350.0
        elif pleat_type == "inverted":
            ang = 350.0 if (i % 4) in (1, 2) else 10.0
        elif pleat_type == "accordion":
            ang = 25.0 if i % 2 == 1 else 335.0
        else:
            ang = 30.0 if i % 2 == 1 else 330.0
        internal_lines.append(
            {
                "id": f"{panel_id}_pleat_{i}",
                "points_2d": [[round(x_bot, 5), 0.0], [round(x_top, 5), round(length_m, 5)]],
                "fold_angle_deg": ang,
                "fold_strength": 85.0,
            }
        )

    return {
        "id": panel_id,
        "fabric": fabric,
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "quad_aligned",
        "outer_loop": [[round(x, 5), round(y, 5)] for x, y in pts],
        "named_edges": [
            {"name": "hem", "vertex_indices": [0, 1]},
            {"name": "side_right", "vertex_indices": [1, 2]},
            {"name": "waist", "vertex_indices": [2, 3]},
            {"name": "side_left", "vertex_indices": [3, 0]},
        ],
        "holes": [],
        "internal_lines": internal_lines,
        "zones": [],
        "local_refinements": [
            {
                "edge_or_line": "waist",
                "target_particle_distance_mm": max(10.0, particle_distance_mm * 0.65),
                "band_width_mm": 40.0,
            }
        ],
        "arrange": {
            "kind": "bv_wrap",
            "group": "pelvis",
            "h_norm": 0.45,
            "theta_deg": theta_deg,
            "offset_mm": 12.0 + layer * 6.0,
            "curvature_ratio": 0.55,
        },
    }


def grade_garment(spec: dict[str, Any], target_size: str) -> dict[str, Any]:
    """Proportional ASTM/ISO grade-rule scaling across XS/S/M/L/XL preserving topology & seam ratios."""
    if target_size not in SIZE_GRADE_SCALE:
        raise ValueError(f"Unsupported size '{target_size}'. Expected one of {list(SIZE_GRADE_SCALE)}")
    scales = SIZE_GRADE_SCALE[target_size]
    sx = scales["circumference"]
    sy = scales["length"]

    out = copy.deepcopy(spec)
    out["size"] = target_size
    for panel in out.get("panels", []):
        panel["outer_loop"] = [
            [round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in panel["outer_loop"]
        ]
        panel["holes"] = [
            [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in h]
            for h in panel.get("holes", [])
        ]
        for il in panel.get("internal_lines", []):
            il["points_2d"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in il["points_2d"]]
        for z in panel.get("zones", []):
            z["polygon_2d"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in z["polygon_2d"]]
    return out


def _edge_arc_len(panel: dict[str, Any], edge_name: str) -> float | None:
    pts = panel.get("outer_loop", [])
    for ne in panel.get("named_edges", []):
        if ne["name"] == edge_name:
            idx = ne["vertex_indices"]
            total = 0.0
            for a, b in zip(idx[:-1], idx[1:]):
                pa, pb = pts[a], pts[b]
                total += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            return total
    return None


def wearability_check(
    spec: dict[str, Any],
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> dict[str, Any]:
    prof = get_profile(profile)
    b = body or prof["default_body"]
    issues: list[dict[str, Any]] = []

    waist_sum = 0.0
    bust_span = 0.0
    neck_sum = 0.0
    for p in spec.get("panels", []):
        pid = p["id"]
        xs = [pt[0] for pt in p["outer_loop"]]
        ys = [pt[1] for pt in p["outer_loop"]]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        if width < 0.02 or height < 0.02:
            issues.append(
                {
                    "code": "DEGENERATE_PANEL_DIM",
                    "severity": "error",
                    "panel": pid,
                    "message": f"Panel {pid} has degenerate dimensions ({width:.3f}m x {height:.3f}m)",
                }
            )
        if "bodice" in pid or "shirt" in pid or "jacket" in pid:
            if p.get("layer", 0) == 0:
                bust_span += width
            nl = _edge_arc_len(p, "neckline")
            if nl is not None:
                neck_sum += nl
        if "waist" in {ne["name"] for ne in p.get("named_edges", [])}:
            wl = _edge_arc_len(p, "waist")
            if wl is not None and p.get("layer", 0) == 0:
                waist_sum += wl

    min_ease_factor = 0.90 if profile == "knit_negative_ease" else 0.98
    if bust_span > 0.0 and bust_span < b.bust * min_ease_factor:
        issues.append(
            {
                "code": "BUST_EASE_INSUFFICIENT",
                "severity": "error",
                "metric": round(bust_span, 4),
                "threshold": round(b.bust * min_ease_factor, 4),
                "message": f"Base-layer bodice bust span {bust_span:.3f}m < min {b.bust * min_ease_factor:.3f}m",
            }
        )
    if neck_sum > 0.0 and neck_sum < b.neck * 0.85:
        issues.append(
            {
                "code": "NECKLINE_TOO_TIGHT",
                "severity": "warning",
                "metric": round(neck_sum, 4),
                "threshold": round(b.neck * 0.85, 4),
                "message": f"Combined neckline {neck_sum:.3f}m < 85% of neck girth {b.neck:.3f}m",
            }
        )

    passed = all(it["severity"] != "error" for it in issues)
    return {
        "passed": passed,
        "issue_count": len(issues),
        "issues": issues,
        "checked_bust_span_m": round(bust_span, 4),
        "checked_neck_span_m": round(neck_sum, 4),
        "checked_waist_span_m": round(waist_sum, 4),
    }


def build_procedural_avatar(
    profile: str = "womens_bunka",
    body: BodyMeasurements | None = None,
) -> tuple[list[list[float]], list[list[int]]]:
    """Build a watertight-outward-normal procedural humanoid avatar with torso, neck/head,
    separate left/right leg cylinders, and left/right arm cylinders so all 7 anatomical
    Bounding Volumes (`torso`, `neck`, `pelvis`, `arm_l`, `arm_r`, `leg_l`, `leg_r`) fit accurately."""
    prof = get_profile(profile)
    b = body or prof["default_body"]

    r_bust = b.bust / (2.0 * math.pi)
    r_waist = b.waist / (2.0 * math.pi)
    r_hip = b.hip / (2.0 * math.pi)
    r_neck = b.neck / (2.0 * math.pi)
    r_arm = max(0.038, b.upper_arm / (2.0 * math.pi))
    r_leg = max(0.055, r_hip * 0.44)

    verts: list[list[float]] = []
    tris: list[list[int]] = []

    def add_tube(rings: list[tuple[float, float, float, float, float]], n_seg: int = 16) -> None:
        base = len(verts)
        for cx, y, cz, rx, rz in rings:
            for k in range(n_seg):
                ang = 2.0 * math.pi * k / n_seg
                verts.append(
                    [
                        round(cx + rx * math.sin(ang), 5),
                        round(y, 5),
                        round(cz + rz * math.cos(ang), 5),
                    ]
                )
        for ri in range(len(rings) - 1):
            b0 = base + ri * n_seg
            b1 = base + (ri + 1) * n_seg
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                a, b_i = b0 + k, b0 + kn
                c, d = b1 + kn, b1 + k
                # Outward normal: (b_i - a) x (c - a) = (+tangent) x (+Y) -> outward radial
                tris.append([a, b_i, c])
                tris.append([a, c, d])

    # Central pelvis + torso + neck + head tube
    add_tube(
        [
            (0.0, b.inseam, 0.0, r_hip * 1.02, r_hip * 0.82),
            (0.0, b.waist_height, 0.0, r_waist * 1.02, r_waist * 0.80),
            (0.0, b.waist_height + b.back_length * 0.65, 0.0, r_bust * 1.05, r_bust * 0.85),
            (0.0, b.waist_height + b.back_length, 0.0, r_bust * 0.96, r_bust * 0.76),
            (0.0, b.waist_height + b.back_length + 0.08, 0.0, r_neck, r_neck),
            (0.0, b.height, 0.0, r_neck * 1.25, r_neck * 1.25),
        ],
        n_seg=16,
    )

    # Left (+X) and Right (-X) anatomical legs
    leg_x = r_hip * 0.52
    for sx in (1.0, -1.0):
        add_tube(
            [
                (sx * leg_x, 0.04, 0.0, r_leg * 0.72, r_leg * 0.72),
                (sx * leg_x, b.inseam * 0.52, 0.0, r_leg * 0.85, r_leg * 0.85),
                (sx * leg_x, b.inseam - 0.01, 0.0, r_leg, r_leg * 0.95),
            ],
            n_seg=12,
        )

    # Left (+X) and Right (-X) anatomical arms (outside torso |x| > 0.22 m)
    sh_y = b.waist_height + b.back_length - 0.03
    wrist_y = max(b.inseam * 0.95, sh_y - b.arm_length)
    arm_x = max(0.24, b.shoulder_width * 0.5 + r_arm + 0.03)
    for sx in (1.0, -1.0):
        add_tube(
            [
                (sx * arm_x, wrist_y, 0.0, r_arm * 0.72, r_arm * 0.72),
                (sx * arm_x, 0.5 * (wrist_y + sh_y), 0.0, r_arm * 0.88, r_arm * 0.88),
                (sx * arm_x, sh_y, 0.0, r_arm, r_arm),
            ],
            n_seg=12,
        )

    return verts, tris


def build_tailored_jacket_shirt_benchmark(
    profile: str = "womens_bunka",
    particle_distance_mm: float = 35.0,
) -> dict[str, Any]:
    """Benchmark 1: Three-layer tailored lapel jacket (layer 2) + LayerClone lining (layer 1) + 2-piece sleeves over poplin shirt (layer 0)."""
    prof = get_profile(profile)
    b = prof["default_body"]

    shirt_front = draft_bodice_front(
        "shirt_front", b, profile, fabric="cotton_poplin", layer=0, particle_distance_mm=particle_distance_mm
    )
    shirt_back = draft_bodice_back(
        "shirt_back", b, profile, fabric="cotton_poplin", layer=0, particle_distance_mm=particle_distance_mm
    )

    jacket_front = draft_bodice_front(
        "jacket_front", b, profile, fabric="wool_melton", layer=2, particle_distance_mm=particle_distance_mm
    )
    jacket_front["zones"].append(
        {
            "id": "front_fusible_interfacing",
            "kind": "bond",
            "polygon_2d": [[-0.08, 0.05], [0.08, 0.05], [0.08, 0.36], [-0.08, 0.36]],
            "stretch_scale": 1.5,
            "bend_scale": 2.8,
            "thickness_scale": 1.2,
        }
    )
    jacket_back = draft_bodice_back(
        "jacket_back", b, profile, fabric="wool_melton", layer=2, particle_distance_mm=particle_distance_mm
    )
    jacket_lining_back = {
        "id": "jacket_lining_back",
        "fabric": "silk_satin",
        "layer": 1,
        "grain_deg": 0.0,
        "particle_distance_mm": particle_distance_mm,
        "mesh_mode": "tri",
        "outer_loop": copy.deepcopy(jacket_back["outer_loop"]),
        "named_edges": copy.deepcopy(jacket_back["named_edges"]),
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "layer_clone",
            "source_panel": "jacket_back",
            "mode": "under",
            "turned_seam": True,
        },
    }
    collar = draft_collar(
        "lapel", "jacket_lapel_collar", b, fabric="wool_melton", layer=3, particle_distance_mm=particle_distance_mm
    )
    sl_top, sl_under, sl_seams = draft_two_piece_jacket_sleeve(
        "left", b, profile, fabric="wool_melton", layer=2, particle_distance_mm=particle_distance_mm
    )

    seams = [
        {
            "id": "shirt_side_right",
            "side_m": [{"panel": "shirt_front", "edge": "side_right"}],
            "side_n": [{"panel": "shirt_back", "edge": "side_right"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "shirt_side_left",
            "side_m": [{"panel": "shirt_front", "edge": "side_left"}],
            "side_n": [{"panel": "shirt_back", "edge": "side_left"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "shirt_shoulder_right",
            "side_m": [{"panel": "shirt_front", "edge": "shoulder_right"}],
            "side_n": [{"panel": "shirt_back", "edge": "shoulder_right"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "tape": {"stiffness": 60.0, "width_mm": 8.0},
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "shirt_shoulder_left",
            "side_m": [{"panel": "shirt_front", "edge": "shoulder_left"}],
            "side_n": [{"panel": "shirt_back", "edge": "shoulder_left"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "tape": {"stiffness": 60.0, "width_mm": 8.0},
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "jacket_side_right",
            "side_m": [{"panel": "jacket_front", "edge": "side_right"}],
            "side_n": [{"panel": "jacket_back", "edge": "side_right"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "jacket_side_left",
            "side_m": [{"panel": "jacket_front", "edge": "side_left"}],
            "side_n": [{"panel": "jacket_back", "edge": "side_left"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "jacket_shoulder_right",
            "side_m": [{"panel": "jacket_front", "edge": "shoulder_right"}],
            "side_n": [{"panel": "jacket_back", "edge": "shoulder_right"}],
            "reverse": "reversed",
            "seam_type": "turned",
            "fold_angle_deg": 180.0,
            "fold_strength": 60.0,
            "tape": {"stiffness": 80.0, "width_mm": 10.0},
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "jacket_shoulder_left",
            "side_m": [{"panel": "jacket_front", "edge": "shoulder_left"}],
            "side_n": [{"panel": "jacket_back", "edge": "shoulder_left"}],
            "reverse": "reversed",
            "seam_type": "turned",
            "fold_angle_deg": 180.0,
            "fold_strength": 60.0,
            "tape": {"stiffness": 80.0, "width_mm": 10.0},
            "weld": True,
            "add_bend_across_weld": True,
        },
        *sl_seams,
    ]
    return {
        "schema_version": "2.0",
        "name": "tailored_jacket_shirt_benchmark",
        "profile": profile,
        "fabrics": {},
        "panels": [shirt_front, shirt_back, jacket_front, jacket_back, jacket_lining_back, collar, sl_top, sl_under],
        "seams": seams,
        "elastics": [],
        "solver": {
            "frames": 10,
            "two_stage_weld": True,
            "substeps": 4,
            "gs_iters": 4,
            "jacobi_iters": 1,
            "post_collision_passes": 6,
            "polish_passes": 2,
            "layer_shock": 5.0,
            "deflate_offset_m": 0.008,
            "max_contacts_per_vert": 128,
        },
    }


def build_trousers_shirred_blouse_benchmark(
    profile: str = "womens_bunka",
    particle_distance_mm: float = 35.0,
) -> dict[str, Any]:
    """Benchmark 2: High-waist trousers + shirred silk blouse with elastic waist & box-pleated peplum."""
    prof = get_profile(profile)
    b = prof["default_body"]

    tr_fl = draft_trousers_front("left", b, profile, fabric="denim_12oz", layer=0, particle_distance_mm=particle_distance_mm)
    tr_bl = draft_trousers_back("left", b, profile, fabric="denim_12oz", layer=0, particle_distance_mm=particle_distance_mm)
    blouse_front = draft_bodice_front("blouse_front", b, profile, fabric="silk_satin", layer=1, particle_distance_mm=particle_distance_mm)
    blouse_back = draft_bodice_back("blouse_back", b, profile, fabric="silk_satin", layer=1, particle_distance_mm=particle_distance_mm)
    peplum = draft_pleated_skirt_panel(
        "blouse_peplum",
        waist_span_m=b.waist * 0.55,
        length_m=0.22,
        pleat_type="box",
        pleat_count=4,
        pleat_depth_m=0.025,
        fabric="silk_satin",
        layer=1,
        particle_distance_mm=particle_distance_mm,
    )
    seams = [
        {
            "id": "trouser_left_outseam",
            "side_m": [{"panel": "trouser_front_left", "edge": "outseam"}],
            "side_n": [{"panel": "trouser_back_left", "edge": "outseam"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "trouser_left_inseam",
            "side_m": [{"panel": "trouser_front_left", "edge": "inseam"}],
            "side_n": [{"panel": "trouser_back_left", "edge": "inseam"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "blouse_side_right",
            "side_m": [{"panel": "blouse_front", "edge": "side_right"}],
            "side_n": [{"panel": "blouse_back", "edge": "side_right"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "blouse_side_left",
            "side_m": [{"panel": "blouse_front", "edge": "side_left"}],
            "side_n": [{"panel": "blouse_back", "edge": "side_left"}],
            "reverse": "reversed",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
        {
            "id": "blouse_peplum_waist",
            "side_m": [{"panel": "blouse_front", "edge": "waist"}],
            "side_n": [{"panel": "blouse_peplum", "edge": "waist"}],
            "reverse": "auto",
            "seam_type": "flat",
            "weld": True,
            "add_bend_across_weld": True,
        },
    ]
    elastics = [
        {
            "id": "blouse_waist_shirring",
            "panel": "blouse_front",
            "edge_or_line": "waist",
            "t0": 0.0,
            "t1": 1.0,
            "ratio": 0.72,
            "strength": 65.0,
        }
    ]
    return {
        "schema_version": "2.0",
        "name": "trousers_shirred_blouse_benchmark",
        "profile": profile,
        "fabrics": {},
        "panels": [tr_fl, tr_bl, blouse_front, blouse_back, peplum],
        "seams": seams,
        "elastics": elastics,
        "solver": {
            "frames": 10,
            "two_stage_weld": True,
            "substeps": 4,
            "gs_iters": 4,
            "jacobi_iters": 1,
            "post_collision_passes": 4,
            "polish_passes": 2,
            "layer_shock": 4.0,
            "deflate_offset_m": 0.008,
            "max_contacts_per_vert": 128,
        },
    }
