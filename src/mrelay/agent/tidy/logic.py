# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/scene_tidy.py
# (origin_outside, holder and mesh rules)
"""Scene tidy rules: which Empties hold a group and which meshes have a stray origin. Pure Python, no bpy."""

from __future__ import annotations

# Modifiers that do not measure from the object's origin: moving the origin leaves their result as it was.
ORIGIN_SAFE_MODIFIERS = frozenset(
    {
        "BEVEL",
        "SUBSURF",
        "SOLIDIFY",
        "WEIGHTED_NORMAL",
        "TRIANGULATE",
        "EDGE_SPLIT",
        "DECIMATE",
        "WIREFRAME",
        "NORMAL_EDIT",
    }
)
GEOMETRY_TYPES = frozenset(
    {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"}
)
# Custom properties that mark a group root (a model group the transform tool moves whole).
GROUP_MARKS = ("mrelay_group",)
# Imported or generated media roots: their objects are not re-centred or regrouped.
IMPORT_MARKS = ("mrelay_media_local", "mrelay_media_cloud")
# An origin this close to the box (a share of the box's largest side, at least 1 cm) counts as on it.
MARGIN_SHARE = 0.05
MARGIN_MIN = 0.01


def origin_outside(low: tuple[float, float, float], high: tuple[float, float, float]) -> bool:
    """Whether the local origin (0, 0, 0) lies outside the box low-high widened by the margin."""
    size = max(high[axis] - low[axis] for axis in range(3))
    margin = max(size * MARGIN_SHARE, MARGIN_MIN)
    return any(low[axis] - margin > 0.0 or high[axis] + margin < 0.0 for axis in range(3))


def is_holder(kind: str, part_kinds: list[str], *, grouped: bool, animated: bool, constrained: bool) -> bool:
    """An Empty that only holds two or more geometry parts and is not a group, animated or constrained yet."""
    if kind != "EMPTY" or grouped or animated or constrained:
        return False
    return len(part_kinds) >= 2 and all(part in GEOMETRY_TYPES for part in part_kinds)


def can_recentre(
    kind: str,
    *,
    users: int,
    linked: bool,
    children: int,
    constrained: bool,
    animated: bool,
    modifiers: list[str],
    has_vertices: bool,
) -> bool:
    """A mesh whose origin may move: one user, not linked, no children, no constraints or animation,
    and only modifiers that do not measure from the origin."""
    if kind != "MESH" or users != 1 or linked or children or constrained or animated or not has_vertices:
        return False
    return all(modifier in ORIGIN_SAFE_MODIFIERS for modifier in modifiers)


def centre_of(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """The middle of the axis-aligned box around the points."""
    low = tuple(min(p[axis] for p in points) for axis in range(3))
    high = tuple(max(p[axis] for p in points) for axis in range(3))
    return tuple((low[axis] + high[axis]) * 0.5 for axis in range(3))
