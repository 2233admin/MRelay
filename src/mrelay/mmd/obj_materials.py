# SPDX-License-Identifier: GPL-3.0-only
"""Repair missing image paths on freshly imported OBJ objects, never in place."""

import os
from pathlib import Path, PureWindowsPath

import bpy


def _local(path):
    # Never stat a UNC address or a mapped network drive from an untrusted MTL.
    if str(path).startswith(("\\\\", "//")):
        return False
    if os.name == "nt":
        try:
            return bool(path.anchor) and any(
                path.anchor.casefold() == mount.casefold()
                for volume in os.listvolumes()
                for mount in os.listmounts(volume)
            )
        except (AttributeError, OSError):
            return False
    return True


def _missing(image):
    if (
        not image
        or image.library
        or image.source != "FILE"
        or image.packed_file
        or image.has_data
        or image.is_dirty
        or not image.filepath
    ):
        return None
    # has_data is also false for valid textures waiting for their first draw.
    # Check the source on disk without forcing a load or changing its filepath.
    raw = image.filepath
    src = Path(bpy.path.abspath(raw))
    if _local(src):
        try:
            if src.is_file():
                return None
        except (ValueError, OSError):
            # Some importers prepend the OBJ folder to an old drive letter.
            if ":" not in str(src)[len(src.anchor) :]:
                return None
    name = PureWindowsPath(raw).name
    if not name or ":" in name or name in (".", ".."):
        return None
    return name.casefold()


def _neighbors(folder):
    matches = {}
    with os.scandir(folder) as entries:
        for ent in entries:
            if not ent.is_file(follow_symlinks=False) or ent.is_symlink():
                continue
            key = ent.name.casefold()
            if key in matches:
                matches[key] = None  # never guess between two spellings
            else:
                matches[key] = ent.path
    return matches


def _load(filename, original):
    """Use a private image so color settings cannot leak into existing materials."""
    image = None
    try:
        image = bpy.data.images.load(filename, check_existing=False)
        if min(image.size) <= 0:
            raise ValueError("未能解码贴图")
        if original.colorspace_settings.is_data:
            image.colorspace_settings.is_data = True
        image.alpha_mode = original.alpha_mode
        return image
    except (RuntimeError, OSError, TypeError, ValueError):
        if image is not None and not image.users:
            bpy.data.images.remove(image)
        return None


def repair(path, meshes, notes):
    """Return the number of repaired image nodes on the provided new OBJ meshes.

    Blender's OBJ importer already reads MTL options, including filenames with
    spaces. Use those exact image references; do not reinterpret shader inputs,
    create absent maps, search other folders or rewrite external files.
    """
    path = Path(path)
    if path.suffix.lower() != ".obj" or not _local(path.absolute()):
        return 0
    files = None
    loaded, replacements, missing = {}, {}, set()
    count = 0
    for obj in meshes:
        if obj.type != "MESH" or obj.library or obj.data.library:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or mat.library or not mat.node_tree:
                continue
            if mat not in replacements:
                edits = {}
                for node in mat.node_tree.nodes:
                    if node.type != "TEX_IMAGE":
                        continue
                    key = _missing(node.image)
                    if key is None:
                        continue
                    if files is None:
                        try:
                            files = _neighbors(path.absolute().parent)
                        except OSError:
                            files = {}
                    filename = files.get(key)
                    if filename and node.image not in loaded:
                        loaded[node.image] = _load(filename, node.image)
                    replacement = loaded.get(node.image)
                    if replacement:
                        edits[node.name] = replacement
                    else:
                        missing.add(key)
                copy = None
                if edits:
                    copy = mat.copy()
                    for name, image in edits.items():
                        copy.node_tree.nodes[name].image = image
                    count += len(edits)
                replacements[mat] = copy
            copy = replacements[mat]
            if copy:
                if slot.link == "DATA" and obj.data.users > 1:
                    slot.link = "OBJECT"
                slot.material = copy
    if count:
        notes.append(f"OBJ 已从同目录恢复 {count} 个贴图节点")
    if missing:
        notes.append(f"OBJ 仍有 {len(missing)} 张贴图缺失或无法读取，保留原引用")
    return count
