# SPDX-License-Identifier: GPL-3.0-only
"""Blender's asset catalogs: the folders of the asset browser, one text file at the root of a library.

Pure Python: no bpy, no network.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

FILE = "blender_assets.cats.txt"
_HEADER = "# This is an Asset Catalog Definition file for Blender.\n\nVERSION 1\n\n"
_SPACE = uuid.UUID("6f0b1c0e-3f5e-4c55-9a55-4d52656c6179")


def read(root: Path) -> dict[str, str]:
    """path -> id of every catalog of a library."""
    try:
        lines = (root / FILE).read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return {}
    found = {}
    for line in lines:
        parts = line.strip().split(":")
        if len(parts) >= 2 and not line.startswith("#"):
            found.setdefault(parts[1].strip(), parts[0].strip())
    return found


def ensure(root: Path, path: str) -> str:
    """The id of a catalog, added to the file if it is not there. Every other line stays as it is.

    A new id follows from the path, so two libraries, or one whose file was lost, agree on it.
    """
    known = read(root)
    if path in known:
        return known[path]
    file, ident = root / FILE, str(uuid.uuid5(_SPACE, path))
    text = file.read_text(encoding="utf-8-sig") if file.is_file() else _HEADER
    if not text.endswith("\n"):
        text += "\n"
    fresh = file.with_name(FILE + ".new")
    fresh.write_text(f"{text}{ident}:{path}:{path.replace('/', '-')}\n", encoding="utf-8")
    os.replace(fresh, file)
    return ident
