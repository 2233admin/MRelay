# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/blender_scene/image_review_tools.py
# (compare_crop)
"""Local checks on saved images: crop against its source rectangle, content box and edge contact.
Pure numpy, no bpy."""

from __future__ import annotations

import numpy as np

MISMATCH_SAMPLES = 5
MAX_SCALE = 64
MAX_TOLERANCE = 255


def content_report(rgba: np.ndarray) -> dict:
    """Size, alpha use, the box that holds non-transparent pixels, and whether that box touches an edge.

    rgba is (height, width, 4) uint8 with row 0 at the top."""
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    alpha = rgba[:, :, 3]
    visible = alpha > 0
    total = int(alpha.size)
    report: dict = {
        "size": [width, height],
        "transparent_share": round(float(np.count_nonzero(~visible)) / total, 6) if total else 0.0,
        "has_alpha": bool(np.any(alpha < 255)),
        "content_box": None,
        "touches_edges": [],
    }
    if not visible.any():
        return report
    rows = np.flatnonzero(visible.any(axis=1))
    columns = np.flatnonzero(visible.any(axis=0))
    left, right = int(columns[0]), int(columns[-1])
    top, bottom = int(rows[0]), int(rows[-1])
    report["content_box"] = {"x": left, "y": top, "width": right - left + 1, "height": bottom - top + 1}
    edges = []
    if top == 0:
        edges.append("top")
    if bottom == height - 1:
        edges.append("bottom")
    if left == 0:
        edges.append("left")
    if right == width - 1:
        edges.append("right")
    report["touches_edges"] = edges
    return report


def compare_crop(
    source: np.ndarray,
    crop: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    scale: int,
    tolerance: int,
) -> dict:
    """Compare crop with source[y:y+height, x:x+width], nearest-neighbour upscaled by scale. Pure function."""
    source_height, source_width = int(source.shape[0]), int(source.shape[1])
    expected_size = [width * scale, height * scale]
    crop_size = [int(crop.shape[1]), int(crop.shape[0])]
    report: dict = {
        "source_size": [source_width, source_height],
        "crop_size": crop_size,
        "expected_crop_size": expected_size,
        "rect": {"x": x, "y": y, "width": width, "height": height},
        "scale": scale,
        "tolerance": tolerance,
    }
    problems = []
    if x + width > source_width or y + height > source_height:
        problems.append(
            f"rect reaches ({x + width}, {y + height}) but the source is {source_width}x{source_height} px"
        )
    if crop_size != expected_size:
        problems.append(
            f"crop is {crop_size[0]}x{crop_size[1]} px; expected {expected_size[0]}x{expected_size[1]} px"
        )
    if problems:
        report["match"] = False
        report["problems"] = problems
        return report
    expected = source[y : y + height, x : x + width]
    if scale > 1:
        expected = np.repeat(np.repeat(expected, scale, axis=0), scale, axis=1)
    difference = np.abs(expected.astype(np.int16) - crop.astype(np.int16))
    per_pixel = difference.max(axis=2)
    mismatched = np.argwhere(per_pixel > tolerance)
    total = int(per_pixel.size)
    report["mismatched_pixels"] = int(mismatched.shape[0])
    report["total_pixels"] = total
    report["max_channel_difference"] = int(difference.max()) if total else 0
    report["match"] = mismatched.shape[0] == 0
    if mismatched.shape[0]:
        samples = []
        for row, column in mismatched[:MISMATCH_SAMPLES]:
            samples.append(
                {
                    "crop_xy": [int(column), int(row)],
                    "source_xy": [x + int(column) // scale, y + int(row) // scale],
                    "expected_rgba": [int(value) for value in expected[row, column]],
                    "actual_rgba": [int(value) for value in crop[row, column]],
                }
            )
        report["first_mismatches"] = samples
    return report


def blender_pixels_to_rgba(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Blender stores float RGBA with row 0 at the bottom; return uint8 with row 0 at the top."""
    rgba = np.clip(np.asarray(pixels, dtype=np.float32).reshape(height, width, 4) * 255.0 + 0.5, 0, 255)
    return np.flipud(rgba).astype(np.uint8)
