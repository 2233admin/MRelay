# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/scene_build_tools.py (structured spec, bounded sizes).
# The cloud planning that wrote such specs in the original is not ported.
"""Scene build from a structured spec: validation and bounds. Pure Python, no bpy."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MAX_ITEMS = 200
MAX_NAME_CHARS = 63
SHAPES = ("box", "sphere", "cylinder", "cone", "torus")
MIN_SIZE = 0.001
MAX_SIZE = 1000.0
MAX_OFFSET = 10_000.0


@dataclass(frozen=True)
class Item:
    name: str
    shape: str
    size: tuple[float, float, float]
    location: tuple[float, float, float]
    rotation: tuple[float, float, float]
    collection: str
    color: tuple[float, float, float] | None


def _vec(
    raw: Any, where: str, *, low: float, high: float, default: float | None = None
) -> tuple[float, float, float]:
    if raw is None and default is not None:
        return (default, default, default)
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"{where} must be a list of 3 numbers")
    out = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{where} must hold finite numbers")
        if not low <= value <= high:
            raise ValueError(f"{where} is out of range {low} to {high}")
        out.append(float(value))
    return (out[0], out[1], out[2])


def _text(raw: Any, where: str, *, required: bool) -> str:
    if raw is None or raw == "":
        if required:
            raise ValueError(f"{where} is required")
        return ""
    if not isinstance(raw, str) or len(raw) > MAX_NAME_CHARS:
        raise ValueError(f"{where} must be text up to {MAX_NAME_CHARS} characters")
    return raw.strip()


def parse_items(spec: str) -> list[Item]:
    """Parse and check the JSON spec: {"items": [...]}. Raises ValueError naming the field at fault."""
    try:
        document = json.loads(spec)
    except json.JSONDecodeError as error:
        raise ValueError(f"spec 不是有效 JSON：{error}") from error
    if not isinstance(document, dict) or set(document) - {"items"}:
        raise ValueError('spec must be an object with only "items"')
    raw_items = document.get("items")
    if not isinstance(raw_items, list) or not 1 <= len(raw_items) <= MAX_ITEMS:
        raise ValueError(f"items must contain 1 to {MAX_ITEMS} entries")
    items: list[Item] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_items):
        where = f"items[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} must be an object")
        unknown = set(raw) - {"name", "shape", "size", "location", "rotation", "collection", "color"}
        if unknown:
            raise ValueError(f"{where} has unsupported field(s): {', '.join(sorted(unknown))}")
        name = _text(raw.get("name"), f"{where}.name", required=True)
        if name in seen:
            raise ValueError(f"{where}.name {name} is used twice")
        seen.add(name)
        shape = raw.get("shape", "box")
        if shape not in SHAPES:
            raise ValueError(f"{where}.shape must be one of: {', '.join(SHAPES)}")
        color = raw.get("color")
        items.append(
            Item(
                name=name,
                shape=shape,
                size=_vec(raw.get("size"), f"{where}.size", low=MIN_SIZE, high=MAX_SIZE, default=1.0),
                location=_vec(
                    raw.get("location"), f"{where}.location", low=-MAX_OFFSET, high=MAX_OFFSET, default=0.0
                ),
                rotation=_vec(
                    raw.get("rotation"), f"{where}.rotation", low=-math.tau, high=math.tau, default=0.0
                ),
                collection=_text(raw.get("collection"), f"{where}.collection", required=False),
                color=None if color is None else _vec(color, f"{where}.color", low=0.0, high=1.0),
            )
        )
    return items


MAX_SAMPLES = 64
TOP_COLOURS = 5


def analyse_pixels(flat: Sequence[float], width: int, height: int) -> dict[str, Any]:
    """Colour and shape summary of a row-major RGBA float image, sampled on a grid of at most
    MAX_SAMPLES per side. Only this summary leaves the machine; the pixels are not kept."""
    if width < 1 or height < 1 or len(flat) != width * height * 4:
        raise ValueError("image size does not match its pixels")
    step = max(1, math.ceil(max(width, height) / MAX_SAMPLES))
    counts: Counter[tuple[int, int, int]] = Counter()
    total = opaque = 0
    luma = 0.0
    for y in range(0, height, step):
        for x in range(0, width, step):
            i = (y * width + x) * 4
            r, g, b, a = flat[i : i + 4]
            total += 1
            if a < 0.5:
                continue
            opaque += 1
            bins = tuple(min(15, max(0, int(c * 16))) for c in (r, g, b))
            counts[bins] += 1
            luma += 0.2126 * r + 0.7152 * g + 0.0722 * b
    colours = [
        {
            "hex": "#" + "".join(f"{min(255, int((k + 0.5) * 16)):02x}" for k in key),
            "share": round(n / opaque, 3),
        }
        for key, n in counts.most_common(TOP_COLOURS)
    ]
    return {
        "width": width,
        "height": height,
        "aspect": round(width / height, 3),
        "opaque_share": round(opaque / total, 3),
        "mean_luma": round(luma / opaque, 3) if opaque else 0.0,
        "colours": colours,
    }
