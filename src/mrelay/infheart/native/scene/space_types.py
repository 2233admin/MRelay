# SPDX-License-Identifier: GPL-3.0-only
# Tripo, InfHeartOS spaces/models.py. MRelay 2026-12-14: local map data types only.
"""Saved location values and immutable map cards; no GUI or Blender imports."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpaceCard:
    id: str
    name: str
    cover: Any = None
    current: bool = False
    object_count: int = 0
    group_id: str = ""
    position: tuple[float, float] = (0.0, 0.0)
    media_counts: tuple[tuple[str, int], ...] = ()
    task_count: int = 0
    writable: bool = True


@dataclass(frozen=True)
class SpaceGroup:
    id: str
    name: str


@dataclass(frozen=True)
class SpaceRelation:
    id: str
    source_id: str
    target_id: str
    kind: str = "workflow"
    label: str = ""
    count: int = 1
    valid: bool = True


