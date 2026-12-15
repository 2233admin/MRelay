# SPDX-License-Identifier: GPL-3.0-only
"""Scene diffs and the verify.* math. Pure Python: takes plain lists and dicts, never imports bpy.

Frames: world space is Z-up; a camera looks down its local -Z axis, as in Blender."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from typing import Any

FIELDS = ("parent", "location", "rotation", "scale", "bbox_min", "bbox_max", "materials", "visible")
_CHECKPOINT = re.compile(r"[0-9a-f]{16}")
Vec = Sequence[float]
Matrix = Sequence[Sequence[float]]


def checkpoint_id_ok(value: str) -> bool:
    return bool(_CHECKPOINT.fullmatch(value))


def names_of(text: str) -> list[str]:
    """A comma-separated object list. Empty text means nothing was given."""
    return [part.strip() for part in text.split(",") if part.strip()]


def _same(a: Any, b: Any, eps: float) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, eps) for x, y in zip(a, b, strict=True))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= eps * max(1.0, abs(a), abs(b))
    return a == b


def diff(old: Iterable[Mapping[str, Any]], new: Iterable[Mapping[str, Any]], eps: float = 1e-6) -> dict:
    """Object-level changes between two snapshots, keyed by name."""
    before = {o["name"]: o for o in old}
    after = {o["name"]: o for o in new}
    changed = []
    for name in sorted(before.keys() & after.keys()):
        fields = [f for f in FIELDS if not _same(before[name].get(f), after[name].get(f), eps)]
        if fields:
            changed.append({"name": name, "fields": fields})
    return {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "changed": changed,
    }


def grounded(objects: Iterable[Mapping[str, Any]], tolerance: float, floor_z: float = 0.0) -> dict:
    """Lowest world point of each object must sit on the support plane within tolerance."""
    failures = []
    for obj in objects:
        gap = obj["bbox_min"][2] - floor_z
        if abs(gap) > tolerance:
            failures.append({"name": obj["name"], "gap": round(gap, 9)})
    return {"ok": not failures, "failures": failures}


def _inverse3(m: Matrix) -> list[list[float]]:
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    g, h, i = m[2][0], m[2][1], m[2][2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("camera transform is singular")
    inv = [
        [(e * i - f * h), -(b * i - c * h), (b * f - c * e)],
        [-(d * i - f * g), (a * i - c * g), -(a * f - c * d)],
        [(d * h - e * g), -(a * h - b * g), (a * e - b * d)],
    ]
    return [[x / det for x in row] for row in inv]


def world_to_camera(camera_world: Matrix, point: Vec) -> tuple[float, float, float]:
    """Express a world point in camera space, using the inverse of the camera's affine transform."""
    rot = [list(row[:3]) for row in camera_world[:3]]
    origin = [camera_world[i][3] for i in range(3)]
    inv = _inverse3(rot)
    d = [point[i] - origin[i] for i in range(3)]
    return tuple(sum(inv[r][k] * d[k] for k in range(3)) for r in range(3))  # type: ignore[return-value]


def _half_extent(size: float, aspect: float, fit: str) -> tuple[float, float]:
    """Half the frame's width and height, for a size applied along the chosen axis."""
    horizontal = fit == "HORIZONTAL" or (fit == "AUTO" and aspect >= 1)
    if horizontal:
        half_w = size / 2
        return half_w, half_w / aspect
    half_h = size / 2
    return half_h * aspect, half_h


def project(camera: Mapping[str, Any], aspect: float, point_world: Vec) -> tuple[float, float, float] | None:
    """Normalised image coordinates in [-1, 1] and depth. None when the point is behind the camera."""
    x, y, z = world_to_camera(camera["matrix_world"], point_world)
    kind = camera.get("type", "PERSP")
    shift_x, shift_y = float(camera.get("shift_x", 0.0)), float(camera.get("shift_y", 0.0))
    off_x = 2 * shift_x * (1.0 if aspect >= 1 else 1.0 / aspect)
    off_y = 2 * shift_y * (aspect if aspect >= 1 else 1.0)
    if kind == "ORTHO":
        half_w, half_h = _half_extent(float(camera["ortho_scale"]), aspect, "AUTO")
        return x / half_w - off_x, y / half_h - off_y, -z
    if z >= 0:
        return None
    depth = -z
    fit = camera.get("sensor_fit", "AUTO")
    size = float(camera["sensor_height"] if fit == "VERTICAL" else camera["sensor_width"])
    half_w, half_h = _half_extent(size, aspect, fit)
    lens = float(camera["lens"])
    return lens * x / depth / half_w - off_x, lens * y / depth / half_h - off_y, depth


def _corners(obj: Mapping[str, Any]) -> list[tuple[float, ...]]:
    lo, hi = obj["bbox_min"], obj["bbox_max"]
    return list(product(*[(lo[i], hi[i]) for i in range(3)]))


def in_frame(
    objects: Iterable[Mapping[str, Any]], camera: Mapping[str, Any], aspect: float, margin: float
) -> dict:
    """Every bbox corner must land inside the frame, leaving `margin` (a fraction of the frame) free."""
    limit = 1.0 - 2.0 * margin
    failures = []
    for obj in objects:
        for corner in _corners(obj):
            hit = project(camera, aspect, corner)
            if hit is None:
                failures.append({"name": obj["name"], "reason": "behind"})
                break
            if abs(hit[0]) > limit or abs(hit[1]) > limit:
                failures.append({"name": obj["name"], "reason": "outside"})
                break
    return {"ok": not failures, "failures": failures}


def no_overlap(objects: Sequence[Mapping[str, Any]], eps: float = 1e-6) -> dict:
    """Pairs of axis-aligned boxes whose interiors intersect."""
    pairs = []
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            if all(
                min(a["bbox_max"][k], b["bbox_max"][k]) - max(a["bbox_min"][k], b["bbox_min"][k]) > eps
                for k in range(3)
            ):
                pairs.append([a["name"], b["name"]])
    return {"ok": not pairs, "pairs": pairs}


def luma(flat_rgba: Sequence[float]) -> list[float]:
    """Rec. 709 luminance of a flat RGBA pixel buffer, as Blender stores images."""
    if len(flat_rgba) % 4:
        raise ValueError("pixel buffer must hold RGBA quadruples")
    return [
        0.2126 * flat_rgba[i] + 0.7152 * flat_rgba[i + 1] + 0.0722 * flat_rgba[i + 2]
        for i in range(0, len(flat_rgba), 4)
    ]


def exposure(values: Sequence[float], low: float, high: float, max_clipped: float = 0.02) -> dict:
    """Fractions of pixels at or below `low` and at or above `high`; ok when both stay within max_clipped."""
    if not values:
        raise ValueError("no pixels to measure")
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("need 0 <= low < high <= 1")
    if not 0.0 <= max_clipped <= 1.0:
        raise ValueError("max_clipped must be between 0 and 1")
    count = len(values)
    clipped_low = sum(1 for v in values if v <= low) / count
    clipped_high = sum(1 for v in values if v >= high) / count
    return {
        "ok": clipped_low <= max_clipped and clipped_high <= max_clipped,
        "clipped_low": round(clipped_low, 6),
        "clipped_high": round(clipped_high, 6),
        "mean": round(sum(values) / count, 6),
    }


def naming(names: Iterable[str], pattern: str) -> dict:
    try:
        rule = re.compile(pattern)
    except re.error as error:
        raise ValueError(f"pattern does not compile: {error}") from error
    bad = sorted(n for n in names if not rule.fullmatch(n))
    return {"ok": not bad, "bad": bad}
