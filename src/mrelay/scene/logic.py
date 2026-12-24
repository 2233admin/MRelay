# SPDX-License-Identifier: GPL-3.0-only
"""Scene origins, reference-sheet grid and framing. Pure Python."""

from __future__ import annotations

import math
from collections.abc import Mapping

SPACING = 4.3
SHEET_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".webm"})


def set_origin(origins: Mapping[str, str | None], child: str, parent: str | None) -> dict[str, str | None]:
    result = dict(origins)
    if parent is None:
        result[child] = None
        return result
    seen = {child}
    cursor: str | None = parent
    while cursor is not None:
        if cursor in seen:
            raise ValueError("来源关系不能成环")
        seen.add(cursor)
        cursor = result.get(cursor)
    result[child] = parent
    return result


def _columns(count: int, columns: int) -> tuple[int, int]:
    if count < 1:
        raise ValueError("场景里没有画板图片")
    columns = min(count, columns)
    return columns, math.ceil(count / columns)


def grid_slots(count: int, columns: int) -> list[tuple[float, float]]:
    columns, rows = _columns(count, columns)
    slots = []
    for index in range(count):
        row, column = divmod(index, columns)
        slots.append(((column - (columns - 1) / 2) * SPACING, ((rows - 1) / 2 - row) * SPACING))
    return slots


def sheet_ortho_scale(
    count: int, columns: int, resolution: tuple[int, int], pixel_aspect: tuple[float, float] = (1.0, 1.0)
) -> float:
    columns, rows = _columns(count, columns)
    aspect = resolution[0] * pixel_aspect[0] / (resolution[1] * pixel_aspect[1])
    return SPACING * max(columns, rows * aspect) * max(1, 1 / aspect)


def plane_half_size(width: int, height: int) -> tuple[float, float]:
    scale = 2 / max(width, height)
    return width * scale, height * scale


def clamp_resolution(width: int, height: int) -> tuple[int, int]:
    return min(65536, max(4, width)), min(65536, max(4, height))


def card_title(title: str, body: str) -> str:
    return title.strip() or body[:20]


def map_slot(index: int) -> tuple[int, int]:
    """Node position for the index-th scene added to the space map: three columns, growing down."""
    return (index % 3) * 310, -(index // 3) * 300


def flow_pairs(origins: Mapping[str, str | None]) -> list[tuple[str, str]]:
    """(origin, scene) for every scene whose origin is another scene in the map, in name order."""
    return [
        (origin, child)
        for child, origin in sorted(origins.items())
        if origin is not None and origin != child and origin in origins
    ]
