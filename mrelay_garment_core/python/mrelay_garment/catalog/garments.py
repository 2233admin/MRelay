"""Parametric pattern block drafters, dart/pleat helpers, grading, benchmark builders, and outfit templates.

Strict DAG Layer L2 (`catalog`): imports only from sibling `.measurements`. Zero per-vertex physics loops.
"""

from __future__ import annotations

import copy
from typing import Any

from .measurements import (
    BodyMeasurements,
    SIZE_GRADE_SCALE,
    get_profile,
    resolve_measurements,
)

# Canonical 6 ready-to-drape outfit templates
OUTFIT_TEMPLATES: tuple[str, ...] = (
    "bodice_shirt",
    "tailored_jacket",
    "trousers",
    "pleated_skirt",
    "a_line_dress",
    "jacket_and_shirt",
)


def list_templates() -> list[str]:
    """Return the canonical list of ready-to-drape outfit template names."""
    return list(OUTFIT_TEMPLATES)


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


def add_pleat_lines(
    panel: dict[str, Any],
    pleat_type: str = "box",
    pleat_count: int = 4,
    fold_strength: float = 85.0,
) -> dict[str, Any]:
    """Add evenly spaced internal pleat crease lines across a panel's bounding box."""
    valid_types = {"knife", "box", "inverted", "accordion", "sunburst"}
    if pleat_type not in valid_types:
        raise ValueError(f"Unsupported pleat_type '{pleat_type}'. Expected one of {sorted(valid_types)}")
    if pleat_count < 1:
        raise ValueError("pleat_count must be >= 1")

    pts = panel.get("outer_loop", [])
    if len(pts) < 3:
        raise ValueError("Panel requires at least 3 vertices in outer_loop to add pleat lines.")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    width = x_max - x_min

    pid = panel["id"]
    n_creases = pleat_count * 2
    lines = panel.setdefault("internal_lines", [])
    for i in range(1, n_creases):
        u = i / n_creases
        x = x_min + u * width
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
        lines.append(
            {
                "id": f"{pid}_pleat_{i}",
                "points_2d": [[round(x, 5), round(y_min, 5)], [round(x, 5), round(y_max, 5)]],
                "fold_angle_deg": ang,
                "fold_strength": float(fold_strength),
            }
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


def grade_panel(
    panel: dict[str, Any],
    target_size: str = "M",
    sx: float | None = None,
    sy: float | None = None,
) -> dict[str, Any]:
    """Proportionally grade a single panel by target alpha size or explicit `(sx, sy)` factors."""
    if sx is None or sy is None:
        if target_size not in SIZE_GRADE_SCALE:
            raise ValueError(f"Unsupported size '{target_size}'. Expected one of {list(SIZE_GRADE_SCALE)}")
        scales = SIZE_GRADE_SCALE[target_size]
        sx = scales["circumference"] if sx is None else float(sx)
        sy = scales["length"] if sy is None else float(sy)
    else:
        sx = float(sx)
        sy = float(sy)

    out = copy.deepcopy(panel)
    out["outer_loop"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in out["outer_loop"]]
    out["holes"] = [
        [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in h]
        for h in out.get("holes", [])
    ]
    for il in out.get("internal_lines", []):
        il["points_2d"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in il["points_2d"]]
    for z in out.get("zones", []):
        z["polygon_2d"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in z["polygon_2d"]]
    if out.get("cut_loop"):
        out["cut_loop"] = [[round(p[0] * sx, 5), round(p[1] * sy, 5)] for p in out["cut_loop"]]
    for anc in out.get("anchors", []):
        if "pos" in anc:
            anc["pos"] = [round(anc["pos"][0] * sx, 5), round(anc["pos"][1] * sy, 5)]
    return out


def grade_garment(spec: dict[str, Any], target_size: str) -> dict[str, Any]:
    """Proportional ASTM/ISO grade-rule scaling across XS/S/M/L/XL preserving topology & seam ratios."""
    if target_size not in SIZE_GRADE_SCALE:
        raise ValueError(f"Unsupported size '{target_size}'. Expected one of {list(SIZE_GRADE_SCALE)}")
    scales = SIZE_GRADE_SCALE[target_size]
    sx = scales["circumference"]
    sy = scales["length"]

    out = copy.deepcopy(spec)
    out["size"] = target_size
    out["panels"] = [grade_panel(p, target_size=target_size, sx=sx, sy=sy) for p in out.get("panels", [])]
    return out


grade_garment_spec = grade_garment


def _default_solver_cfg(frames: int = 10, layer_shock: float = 4.0) -> dict[str, Any]:
    return {
        "frames": frames,
        "two_stage_weld": True,
        "substeps": 4,
        "gs_iters": 4,
        "jacobi_iters": 1,
        "post_collision_passes": 4,
        "polish_passes": 2,
        "layer_shock": layer_shock,
        "deflate_offset_m": 0.008,
        "max_contacts_per_vert": 128,
    }


def _default_solver_v3_cfg(paradigm: str = "avbd_schur_paa") -> dict[str, Any]:
    if paradigm == "xpbd_legacy":
        return {
            "paradigm": "xpbd_legacy",
            "contact_mode": "layer_shock_legacy",
            "strain_model": "hard_clamp_legacy",
        }
    return {
        "paradigm": "avbd_schur_paa",
        "contact_mode": "barrier_filtered_thickness",
        "strain_model": "cubic_inexact_i5",
        "avbd_iters": 12,
        "schur_relaxation": 0.4,
        "paa_period_k": 4,
        "paa_history_m": 4,
        "i5_strain_weight": 2.0,
        "barrier_dhat_mm": 2.0,
        "barrier_eta_mm": 0.5,
    }


def _flat_seam(
    seam_id: str,
    panel_m: str,
    edge_m: str,
    panel_n: str,
    edge_n: str,
    reverse: str = "reversed",
    seam_type: str = "flat",
    tape: dict[str, Any] | None = None,
    fold_angle_deg: float | None = None,
    fold_strength: float | None = None,
) -> dict[str, Any]:
    seam: dict[str, Any] = {
        "id": seam_id,
        "side_m": [{"panel": panel_m, "edge": edge_m}],
        "side_n": [{"panel": panel_n, "edge": edge_n}],
        "reverse": reverse,
        "seam_type": seam_type,
        "weld": True,
        "add_bend_across_weld": True,
    }
    if tape is not None:
        seam["tape"] = tape
    if fold_angle_deg is not None:
        seam["fold_angle_deg"] = fold_angle_deg
    if fold_strength is not None:
        seam["fold_strength"] = fold_strength
    return seam


def _draft_a_line_skirt_panel(
    panel_id: str,
    waist_span_m: float,
    hem_span_m: float,
    length_m: float,
    fabric: str,
    layer: int,
    particle_distance_mm: float,
    theta_deg: float,
) -> dict[str, Any]:
    pts = [
        [-hem_span_m * 0.5, 0.0],
        [hem_span_m * 0.5, 0.0],
        [waist_span_m * 0.5, length_m],
        [-waist_span_m * 0.5, length_m],
    ]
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
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": {
            "kind": "bv_wrap",
            "group": "pelvis",
            "h_norm": 0.45,
            "theta_deg": theta_deg,
            "offset_mm": 12.0 + layer * 6.0,
            "curvature_ratio": 0.58,
        },
    }


def build_tailored_jacket_shirt_benchmark(
    profile: str = "womens_bunka",
    particle_distance_mm: float = 35.0,
    body: BodyMeasurements | None = None,
    shirt_fabric: str = "cotton_poplin",
    jacket_fabric: str = "wool_melton",
    lining_fabric: str = "silk_satin",
) -> dict[str, Any]:
    """Benchmark 1: Three-layer tailored lapel jacket (layer 2) + LayerClone lining (layer 1) + 2-piece sleeves over poplin shirt (layer 0)."""
    prof = get_profile(profile)
    b = body or prof["default_body"]

    shirt_front = draft_bodice_front(
        "shirt_front", b, profile, fabric=shirt_fabric, layer=0, particle_distance_mm=particle_distance_mm
    )
    shirt_back = draft_bodice_back(
        "shirt_back", b, profile, fabric=shirt_fabric, layer=0, particle_distance_mm=particle_distance_mm
    )

    jacket_front = draft_bodice_front(
        "jacket_front", b, profile, fabric=jacket_fabric, layer=2, particle_distance_mm=particle_distance_mm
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
        "jacket_back", b, profile, fabric=jacket_fabric, layer=2, particle_distance_mm=particle_distance_mm
    )
    jacket_lining_back = {
        "id": "jacket_lining_back",
        "fabric": lining_fabric,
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
        "lapel", "jacket_lapel_collar", b, fabric=jacket_fabric, layer=3, particle_distance_mm=particle_distance_mm
    )
    sl_top, sl_under, sl_seams = draft_two_piece_jacket_sleeve(
        "left", b, profile, fabric=jacket_fabric, layer=2, particle_distance_mm=particle_distance_mm
    )

    seams = [
        _flat_seam("shirt_side_right", "shirt_front", "side_right", "shirt_back", "side_right"),
        _flat_seam("shirt_side_left", "shirt_front", "side_left", "shirt_back", "side_left"),
        _flat_seam(
            "shirt_shoulder_right",
            "shirt_front",
            "shoulder_right",
            "shirt_back",
            "shoulder_right",
            tape={"stiffness": 60.0, "width_mm": 8.0},
        ),
        _flat_seam(
            "shirt_shoulder_left",
            "shirt_front",
            "shoulder_left",
            "shirt_back",
            "shoulder_left",
            tape={"stiffness": 60.0, "width_mm": 8.0},
        ),
        _flat_seam("jacket_side_right", "jacket_front", "side_right", "jacket_back", "side_right"),
        _flat_seam("jacket_side_left", "jacket_front", "side_left", "jacket_back", "side_left"),
        _flat_seam(
            "jacket_shoulder_right",
            "jacket_front",
            "shoulder_right",
            "jacket_back",
            "shoulder_right",
            seam_type="turned",
            fold_angle_deg=180.0,
            fold_strength=60.0,
            tape={"stiffness": 80.0, "width_mm": 10.0},
        ),
        _flat_seam(
            "jacket_shoulder_left",
            "jacket_front",
            "shoulder_left",
            "jacket_back",
            "shoulder_left",
            seam_type="turned",
            fold_angle_deg=180.0,
            fold_strength=60.0,
            tape={"stiffness": 80.0, "width_mm": 10.0},
        ),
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


build_benchmark_1_tailored_jacket_shirt = build_tailored_jacket_shirt_benchmark


def build_trousers_shirred_blouse_benchmark(
    profile: str = "womens_bunka",
    particle_distance_mm: float = 35.0,
    body: BodyMeasurements | None = None,
) -> dict[str, Any]:
    """Benchmark 2: High-waist trousers + shirred silk blouse with elastic waist & box-pleated peplum."""
    prof = get_profile(profile)
    b = body or prof["default_body"]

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
        _flat_seam("trouser_left_outseam", "trouser_front_left", "outseam", "trouser_back_left", "outseam"),
        _flat_seam("trouser_left_inseam", "trouser_front_left", "inseam", "trouser_back_left", "inseam"),
        _flat_seam("blouse_side_right", "blouse_front", "side_right", "blouse_back", "side_right"),
        _flat_seam("blouse_side_left", "blouse_front", "side_left", "blouse_back", "side_left"),
        _flat_seam("blouse_peplum_waist", "blouse_front", "waist", "blouse_peplum", "waist", reverse="auto"),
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


build_benchmark_2_trousers_and_shirred_blouse = build_trousers_shirred_blouse_benchmark


def build_template_garment(
    template: str,
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    fabric: str | None = None,
    size: str = "M",
    particle_distance_mm: float = 35.0,
) -> dict[str, Any]:
    """Build a ready-to-drape GarmentSpecV2 dict for any of the 6 canonical outfit templates.

    Supported templates:
    - `bodice_shirt`: tailored bodice front + back with side & shoulder seams.
    - `tailored_jacket`: structured jacket front (with fusible interfacing) + back + LayerClone lining + lapel collar + 2-piece sleeves.
    - `trousers`: full 4-panel tailored trousers (left/right front & back) with outseam, inseam, and center crotch seams.
    - `pleated_skirt`: front + back box-pleated skirt panels sewn along both side seams with elastic waistband.
    - `a_line_dress`: bodice front + back joined at the waist to flared A-line front + back skirt panels.
    - `jacket_and_shirt`: 3-layer tailored jacket + lining + collar + 2-piece sleeve over a cotton poplin shirt.
    """
    prof = get_profile(profile)
    resolved_body = body if body is not None else resolve_measurements(size_code=size, profile=profile)
    key = template.strip().lower()
    avatar_meta = {
        "profile": profile,
        "size": size,
        "measurements": resolved_body.to_dict(),
    }

    if key == "bodice_shirt":
        fab = fabric or "cotton_poplin"
        front = draft_bodice_front(
            "bodice_front", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        back = draft_bodice_back(
            "bodice_back", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        seams = [
            _flat_seam("side_right", "bodice_front", "side_right", "bodice_back", "side_right"),
            _flat_seam("side_left", "bodice_front", "side_left", "bodice_back", "side_left"),
            _flat_seam(
                "shoulder_right",
                "bodice_front",
                "shoulder_right",
                "bodice_back",
                "shoulder_right",
                tape={"stiffness": 60.0, "width_mm": 8.0},
            ),
            _flat_seam(
                "shoulder_left",
                "bodice_front",
                "shoulder_left",
                "bodice_back",
                "shoulder_left",
                tape={"stiffness": 60.0, "width_mm": 8.0},
            ),
        ]
        return {
            "schema_version": "2.0",
            "name": "bodice_shirt",
            "profile": profile,
            "size": size,
            "avatar": avatar_meta,
            "fabrics": {},
            "panels": [front, back],
            "seams": seams,
            "elastics": [],
            "trims": [],
            "solver": _default_solver_cfg(frames=10, layer_shock=4.0),
            "solver_v3": _default_solver_v3_cfg(),
        }

    if key == "tailored_jacket":
        fab = fabric or "wool_melton"
        jacket_front = draft_bodice_front(
            "jacket_front", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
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
            "jacket_back", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        collar = draft_collar(
            "lapel", "jacket_lapel_collar", resolved_body, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        sl_l_top, sl_l_under, sl_l_seams = draft_two_piece_jacket_sleeve(
            "left", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        sl_r_top, sl_r_under, sl_r_seams = draft_two_piece_jacket_sleeve(
            "right", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        seams = [
            _flat_seam("jacket_side_right", "jacket_front", "side_right", "jacket_back", "side_right"),
            _flat_seam("jacket_side_left", "jacket_front", "side_left", "jacket_back", "side_left"),
            _flat_seam(
                "jacket_shoulder_right",
                "jacket_front",
                "shoulder_right",
                "jacket_back",
                "shoulder_right",
                seam_type="turned",
                fold_angle_deg=180.0,
                fold_strength=60.0,
                tape={"stiffness": 80.0, "width_mm": 10.0},
            ),
            _flat_seam(
                "jacket_shoulder_left",
                "jacket_front",
                "shoulder_left",
                "jacket_back",
                "shoulder_left",
                seam_type="turned",
                fold_angle_deg=180.0,
                fold_strength=60.0,
                tape={"stiffness": 80.0, "width_mm": 10.0},
            ),
            *sl_l_seams,
            *sl_r_seams,
        ]
        return {
            "schema_version": "2.0",
            "name": "tailored_jacket",
            "profile": profile,
            "size": size,
            "avatar": avatar_meta,
            "fabrics": {},
            "panels": [
                jacket_front,
                jacket_back,
                collar,
                sl_l_top,
                sl_l_under,
                sl_r_top,
                sl_r_under,
            ],
            "seams": seams,
            "elastics": [],
            "trims": [],
            "solver": _default_solver_cfg(frames=10, layer_shock=5.0),
            "solver_v3": _default_solver_v3_cfg("avbd_schur_paa"),
        }

    if key == "trousers":
        fab = fabric or "wool_melton"
        fl = draft_trousers_front("left", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm)
        bl = draft_trousers_back("left", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm)
        fr = draft_trousers_front("right", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm)
        br = draft_trousers_back("right", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm)
        seams = [
            _flat_seam("trouser_left_outseam", "trouser_front_left", "outseam", "trouser_back_left", "outseam"),
            _flat_seam("trouser_left_inseam", "trouser_front_left", "inseam", "trouser_back_left", "inseam"),
            _flat_seam("trouser_right_outseam", "trouser_front_right", "outseam", "trouser_back_right", "outseam"),
            _flat_seam("trouser_right_inseam", "trouser_front_right", "inseam", "trouser_back_right", "inseam"),
            _flat_seam("trouser_crotch_fly", "trouser_front_left", "crotch_fly", "trouser_front_right", "crotch_fly", reverse="auto"),
            _flat_seam("trouser_crotch_seat", "trouser_back_left", "crotch_seat", "trouser_back_right", "crotch_seat", reverse="auto"),
        ]
        return {
            "schema_version": "2.0",
            "name": "trousers",
            "profile": profile,
            "size": size,
            "avatar": avatar_meta,
            "fabrics": {},
            "panels": [fl, bl, fr, br],
            "seams": seams,
            "elastics": [],
            "trims": [],
            "solver": _default_solver_cfg(frames=10, layer_shock=4.0),
            "solver_v3": _default_solver_v3_cfg(),
        }

    if key == "pleated_skirt":
        fab = fabric or "wool_melton"
        waist_half = 0.5 * (resolved_body.waist + prof["waist_ease"])
        skirt_len = round(resolved_body.inseam * 0.60, 4)
        sf = draft_pleated_skirt_panel(
            "skirt_front",
            waist_span_m=waist_half,
            length_m=skirt_len,
            pleat_type="box",
            pleat_count=4,
            pleat_depth_m=0.025,
            fabric=fab,
            layer=0,
            particle_distance_mm=particle_distance_mm,
            theta_deg=0.0,
        )
        sb = draft_pleated_skirt_panel(
            "skirt_back",
            waist_span_m=waist_half,
            length_m=skirt_len,
            pleat_type="box",
            pleat_count=4,
            pleat_depth_m=0.025,
            fabric=fab,
            layer=0,
            particle_distance_mm=particle_distance_mm,
            theta_deg=180.0,
        )
        seams = [
            _flat_seam("skirt_side_right", "skirt_front", "side_right", "skirt_back", "side_left", reverse="reversed"),
            _flat_seam("skirt_side_left", "skirt_front", "side_left", "skirt_back", "side_right", reverse="reversed"),
        ]
        elastics = [
            {
                "id": "skirt_waistband_front",
                "panel": "skirt_front",
                "edge_or_line": "waist",
                "t0": 0.0,
                "t1": 1.0,
                "ratio": 0.72,
                "strength": 70.0,
            },
            {
                "id": "skirt_waistband_back",
                "panel": "skirt_back",
                "edge_or_line": "waist",
                "t0": 0.0,
                "t1": 1.0,
                "ratio": 0.72,
                "strength": 70.0,
            },
        ]
        return {
            "schema_version": "2.0",
            "name": "pleated_skirt",
            "profile": profile,
            "size": size,
            "avatar": avatar_meta,
            "fabrics": {},
            "panels": [sf, sb],
            "seams": seams,
            "elastics": elastics,
            "trims": [],
            "solver": _default_solver_cfg(frames=10, layer_shock=4.0),
            "solver_v3": _default_solver_v3_cfg("xpbd_legacy"),
        }

    if key == "a_line_dress":
        fab = fabric or "silk_satin"
        bf = draft_bodice_front(
            "bodice_front", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        bb = draft_bodice_back(
            "bodice_back", resolved_body, profile, fabric=fab, layer=0, particle_distance_mm=particle_distance_mm
        )
        waist_half = 0.5 * (resolved_body.waist + prof["waist_ease"])
        hem_half = waist_half * 1.48
        skirt_len = round(resolved_body.inseam * 0.68, 4)
        sf = _draft_a_line_skirt_panel(
            "skirt_front",
            waist_span_m=waist_half,
            hem_span_m=hem_half,
            length_m=skirt_len,
            fabric=fab,
            layer=0,
            particle_distance_mm=particle_distance_mm,
            theta_deg=0.0,
        )
        sb = _draft_a_line_skirt_panel(
            "skirt_back",
            waist_span_m=waist_half,
            hem_span_m=hem_half,
            length_m=skirt_len,
            fabric=fab,
            layer=0,
            particle_distance_mm=particle_distance_mm,
            theta_deg=180.0,
        )
        seams = [
            _flat_seam("bodice_side_right", "bodice_front", "side_right", "bodice_back", "side_right"),
            _flat_seam("bodice_side_left", "bodice_front", "side_left", "bodice_back", "side_left"),
            _flat_seam(
                "bodice_shoulder_right",
                "bodice_front",
                "shoulder_right",
                "bodice_back",
                "shoulder_right",
                tape={"stiffness": 60.0, "width_mm": 8.0},
            ),
            _flat_seam(
                "bodice_shoulder_left",
                "bodice_front",
                "shoulder_left",
                "bodice_back",
                "shoulder_left",
                tape={"stiffness": 60.0, "width_mm": 8.0},
            ),
            _flat_seam("skirt_side_right", "skirt_front", "side_right", "skirt_back", "side_left", reverse="reversed"),
            _flat_seam("skirt_side_left", "skirt_front", "side_left", "skirt_back", "side_right", reverse="reversed"),
            _flat_seam("waist_front", "bodice_front", "waist", "skirt_front", "waist", reverse="auto"),
            _flat_seam("waist_back", "bodice_back", "waist", "skirt_back", "waist", reverse="auto"),
        ]
        return {
            "schema_version": "2.0",
            "name": "a_line_dress",
            "profile": profile,
            "size": size,
            "avatar": avatar_meta,
            "fabrics": {},
            "panels": [bf, bb, sf, sb],
            "seams": seams,
            "elastics": [],
            "trims": [],
            "solver": _default_solver_cfg(frames=10, layer_shock=4.0),
            "solver_v3": _default_solver_v3_cfg("avbd_schur_paa"),
        }

    if key in ("jacket_and_shirt", "tailored_jacket_shirt"):
        spec = build_tailored_jacket_shirt_benchmark(
            profile=profile,
            particle_distance_mm=particle_distance_mm,
            body=resolved_body,
            jacket_fabric=fabric or "wool_melton",
        )
        spec["name"] = "jacket_and_shirt"
        spec["size"] = size
        spec["avatar"] = avatar_meta
        spec.setdefault("trims", [])
        spec["solver_v3"] = _default_solver_v3_cfg("xpbd_legacy")
        return spec

    raise ValueError(
        f"Unknown garment template '{template}'. Available templates: {list(OUTFIT_TEMPLATES)}"
    )


__all__ = [
    "OUTFIT_TEMPLATES",
    "list_templates",
    "add_internal_dart",
    "add_pleat_lines",
    "draft_bodice_front",
    "draft_bodice_back",
    "draft_trousers_front",
    "draft_trousers_back",
    "draft_two_piece_jacket_sleeve",
    "draft_raglan_sleeve",
    "draft_kimono_sleeve",
    "draft_collar",
    "draft_pleated_skirt_panel",
    "grade_panel",
    "grade_garment",
    "grade_garment_spec",
    "build_tailored_jacket_shirt_benchmark",
    "build_benchmark_1_tailored_jacket_shirt",
    "build_trousers_shirred_blouse_benchmark",
    "build_benchmark_2_trousers_and_shirred_blouse",
    "build_template_garment",
]
