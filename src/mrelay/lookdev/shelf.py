# SPDX-License-Identifier: GPL-3.0-only
"""The user's Blender asset library as a shelf: one file per asset, whole with its pictures.

The library is a folder Blender already knows, and its catalogs are Blender's own, so the asset browser shows
everything here without MRelay. Nothing else keeps a list.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path

import bpy
import numpy as np

from ..project import catalogs
from . import toon_nodes, toon_ops

FOLDER = "MRelay"
KINDS = {"material": "材质", "object": "物体", "balls": "光照球", "lights": "布光"}
PARTS = {
    "skin": "皮肤",
    "face": "脸",
    "hair": "头发",
    "cloth": "布料",
    "metal": "金属",
    "eye": "眼睛",
    "brow": "眉毛",
}
NOTE = "mrelay_shelf"  # on the asset: what taking it out needs to know, as JSON
WORLD = "mrelay_shelf_world"  # on a set of lights: the World that goes with them


def libraries():
    """name -> folder of the asset libraries on this computer."""
    known = bpy.context.preferences.filepaths.asset_libraries
    return {
        lib.name: Path(bpy.path.abspath(lib.path)).resolve()
        for lib in known
        if lib.enabled and lib.path and not lib.use_remote_url
    }


def root(name=""):
    found = libraries()
    if not found:
        raise ValueError("还没有资产库：在 偏好设置 > 文件路径 > 资产库 里加一个本机文件夹")
    if name and name not in found:
        raise ValueError(f"没有叫 {name} 的资产库，现有：{'、'.join(found)}")
    return found[name] if name else next(iter(found.values()))


def clean(name):
    """A name that is a file name too, so the file and the asset are called the same."""
    name = re.sub(r"\s+", " ", re.sub(r'[\x00-\x1f<>:"/\\|?*,，]', "_", name)).strip(" .")[:60]
    if not name or re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name):
        raise ValueError("请给资产起个名字")
    return name


def files(base, kind):
    """name -> file of what is stored of a kind. A material lies in the folder of its part."""
    pattern = "*/*.blend" if kind == "material" else "*.blend"
    return {p.stem: p for p in sorted((base / FOLDER / KINDS[kind]).glob(pattern))}


def place(base, kind, name, part=""):
    folder = base / FOLDER / KINDS[kind]
    return (folder / PARTS[part] if part else folder) / f"{name}.blend"


def describe(path):
    """(kind, part) of a stored file, told by its folders; None for any other file."""
    for base in libraries().values():
        with contextlib.suppress(ValueError):
            top, kind, *part, _file = path.resolve().relative_to(base).parts
            names = {v: k for k, v in KINDS.items()}
            parts = {v: k for k, v in PARTS.items()}
            if top == FOLDER and kind in names and len(part) == (names[kind] == "material"):
                return names[kind], parts.get(part[0], "") if part else ""
    return None


def find(name):
    """The file of an asset by its name, or by 'kind/name' where two kinds share one."""
    kind, _, bare = name.rpartition("/")
    found, everything = [], []
    for base in libraries().values():
        for key, label in KINDS.items():
            stored = files(base, key)
            everything += [f"{label}/{n}" for n in stored]
            if bare in stored and kind in ("", label):
                found.append(stored[bare])
    if not found:
        raise ValueError(f"资产库里没有 {name}。现有：{'、'.join(everything[:30]) or '空的'}")
    if len(found) > 1:
        raise ValueError(f"有 {len(found)} 个资产叫 {name}：{'、'.join(map(str, found))}。请写成 分类/名字")
    return found[0]


def browser(ctx):
    """Every open asset browser, as (window, area, region)."""
    for window in ctx.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "FILE_BROWSER" and area.ui_type == "ASSETS":
                yield window, area, next(r for r in area.regions if r.type == "WINDOW")


def picked(ctx):
    """Files of the assets marked in the asset browser."""
    for window, area, region in browser(ctx):
        with ctx.temp_override(window=window, area=area, region=region):
            chosen = [Path(a.full_library_path) for a in bpy.context.selected_assets or () if not a.local_id]
        if chosen:
            return list(dict.fromkeys(chosen))
    return []


def refresh(ctx):
    for window, area, region in browser(ctx):
        with ctx.temp_override(window=window, area=area, region=region), contextlib.suppress(RuntimeError):
            bpy.ops.asset.library_refresh()


# Storing --------------------------------------------------------------------------------------


def needs(item):
    """Everything a data-block takes along when it is written to a file, itself included."""
    uses = {}
    for used, users in bpy.data.user_map().items():
        for user in users:
            uses.setdefault(user, set()).add(used)
    found, todo = {item}, [item]
    while todo:
        fresh = uses.get(todo.pop(), set()) - found
        found |= fresh
        todo += fresh
    return found


def _missing(image):
    if image.packed_file or image.is_dirty or image.source not in ("FILE", "TILED"):
        return False
    path = bpy.path.abspath(image.filepath)
    paths = [path]
    if image.source == "TILED":
        paths = []
        for tile in image.tiles:
            v, u = divmod(tile.number - 1001, 10)
            paths.append(path.replace("<UDIM>", str(tile.number)).replace("<UVTILE>", f"u{u + 1}_v{v + 1}"))
    return not all(Path(p).is_file() for p in paths)


def check(items):
    """Raises for what cannot be put in a file whole."""
    linked = sorted({i.name for i in items if i.library})
    if linked:
        raise ValueError(f"有从别的文件链接来的数据，先做本地化：{'、'.join(linked[:8])}")
    images = [i for i in items if isinstance(i, bpy.types.Image)]
    if lost := sorted(i.name for i in images if _missing(i)):
        raise ValueError(f"找不到贴图文件，存进去也是坏的：{'、'.join(lost[:8])}")
    outside = [i.name for i in images if i.source in ("MOVIE", "SEQUENCE")]
    outside += [i.name for i in items if isinstance(i, (bpy.types.CacheFile, bpy.types.MovieClip))]
    outside += [i.name for i in items if isinstance(i, bpy.types.Volume) and i.filepath]
    if outside:
        raise ValueError(f"视频、图片序列、缓存和体积文件打不进资产：{'、'.join(sorted(outside)[:8])}")


@contextlib.contextmanager
def packed(items):
    """Holds pictures, fonts and sounds inside the file meanwhile. Yields how many pictures there are.

    A picture painted on and not saved stays packed: unpacking it would lose the strokes.
    """
    held, count = [], 0
    try:
        for item in items:
            if not isinstance(item, (bpy.types.Image, bpy.types.VectorFont, bpy.types.Sound)):
                continue
            image = isinstance(item, bpy.types.Image)
            if image:
                if item.source not in ("FILE", "TILED") and not item.is_dirty:
                    continue  # made by Blender from numbers the file holds
                count += 1
            elif item.filepath in ("", "<builtin>"):
                continue
            if item.packed_file and not (image and item.is_dirty):
                continue
            painted = image and item.is_dirty
            item.pack()
            if not item.packed_file:
                raise ValueError(f"{item.name} 打包失败")
            if not painted:
                held.append(item)
        yield count
    finally:
        for item in held:
            item.unpack(method="REMOVE")


@contextlib.contextmanager
def called(item, name):
    """Gives a data-block a name for the moment, though another has it."""
    kind = bpy.data.materials if isinstance(item, bpy.types.Material) else bpy.data.collections
    other, old = kind.get(name), item.name
    if other is item:
        other = None
    if other:
        other.name = f"{name[:40]} {os.urandom(4).hex()}"
    item.name = name
    try:
        yield
    finally:
        item.name = old
        if other:
            other.name = name


def write(base, path, item, note, picture, tags, about):
    """Writes one data-block of ours as an asset. Returns the number of pictures that went along."""
    item[NOTE] = json.dumps(note, ensure_ascii=False)
    item.asset_mark()
    item.asset_data.catalog_id = catalogs.ensure(base, path.parent.relative_to(base).as_posix())
    item.asset_data.description = about
    for tag in tags:
        item.asset_data.tags.new(tag, skip_if_exists=True)
    if picture is not None:
        preview = item.preview_ensure()
        preview.image_size = picture.shape[1::-1]
        preview.image_pixels_float.foreach_set(picture.ravel())
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(path.name + ".new")  # not a .blend yet, so no browser shows half a file
    items = needs(item)
    check(items)
    try:
        with packed(items) as count, called(item, path.stem):
            bpy.data.libraries.write(str(fresh), {item}, fake_user=True, compress=True)
        if path.is_file():
            os.replace(path, path.with_suffix(".blend1"))  # as Blender keeps the version before
        os.replace(fresh, path)
    finally:
        fresh.unlink(missing_ok=True)
    return count


def targets(base, kind, wanted, conflict):
    """Files for (name, part) pairs. A name that is taken stops everything, unless told otherwise."""
    stored = files(base, kind)
    taken = {name.casefold(): path for name, path in stored.items()}
    out, used, clash = [], set(), []
    for name, part in wanted:
        fresh, n = name, 1
        while fresh.casefold() in used or (fresh.casefold() in taken and conflict != "replace"):
            if fresh.casefold() in taken and conflict == "stop":
                clash.append(name)
                break
            n += 1
            fresh = f"{name} {n}"
        used.add(fresh.casefold())
        old = taken.get(fresh.casefold())
        path = place(base, kind, fresh, part)
        if old and old.resolve() != path.resolve() and conflict == "replace":
            raise ValueError(f"{fresh} 已经是另一个部位的材质：{old}，请换个名字")
        out.append(path)
    if clash:
        raise ValueError(
            f"资产库里已有：{'、'.join(clash)}。"
            "换个 name，或写 conflict=rename 另存一份、conflict=replace 替换"
        )
    return out


# Taking out -----------------------------------------------------------------------------------


def load(path, kind):
    """The asset of a file, as a data-block of this file, and what was noted about it."""
    store = "materials" if kind == "material" else "collections"
    with bpy.data.libraries.load(str(path), assets_only=True, clear_asset_data=True) as (inside, here):
        names = getattr(inside, store)[:1]
        setattr(here, store, names)
    if not names or getattr(here, store)[0] is None:
        raise ValueError(f"{path} 里没有资产")
    item = getattr(here, store)[0]
    return item, json.loads(item.get(NOTE, "{}"))


def sun_of(group):
    """The lamp a key light group follows."""
    held = group.animation_data
    for curve in held.drivers if held else ():
        for var in curve.driver.variables:
            if isinstance(var.targets[0].id, bpy.types.Object):
                return var.targets[0].id
    return None


def _follow_one_sun(group, new, scene):
    """One key light per file: what came along with another follows the one that is here."""
    came = [g for g in new if g.name.startswith(toon_nodes.LIGHT)]
    lamps = [s for s in map(sun_of, came) if s is not None]
    sun = bpy.data.objects.get(toon_ops.SUN) or next(iter(lamps), None)
    if sun is None:
        return
    sun.name = toon_ops.SUN
    for lamp in set(lamps) - {sun}:
        lamp.user_remap(sun)
        bpy.data.objects.remove(lamp)
    toon_nodes.light_group(sun)
    if scene and sun.name not in scene.objects:
        scene.collection.objects.link(sun)


def join(new, scene):
    """Makes toon materials from another file use the groups and the key light of this one.

    Blender brings its own copy of every group along, driven by a lamp that is in no scene: a material
    dragged from the asset browser would not notice when the key light here is turned.
    """
    groups = [
        i for i in new if isinstance(i, bpy.types.NodeTree) and "mrelay_npr" in i and "mrelay_values" not in i
    ]
    came = [g for g in groups if g.name.startswith(toon_nodes.LIGHT)]
    if came:
        _follow_one_sun(came[0], groups, scene)
    for group in groups:
        name = re.sub(r"\.\d{3,}$", "", group.name)
        here = bpy.data.node_groups.get(name)
        if here is None or here == group or here.library:
            continue
        if (here.bl_idname, here.get("mrelay_npr")) == (group.bl_idname, group["mrelay_npr"]):
            group.user_remap(here)
            bpy.data.node_groups.remove(group)


@bpy.app.handlers.persistent
def _on_import(context):
    new = [i.id for i in context.import_items if i.id is not None and i.id.library is None]
    if any("mrelay_npr" in i for i in new if isinstance(i, bpy.types.NodeTree)):
        join(new, bpy.context.scene)


def register():
    if _on_import not in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.append(_on_import)


def unregister():
    if _on_import in bpy.app.handlers.blend_import_post:
        bpy.app.handlers.blend_import_post.remove(_on_import)


def read_picture(path):
    """A small square picture as rows of RGBA from the bottom, as previews want it."""
    image = bpy.data.images.load(str(path))
    try:
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(image.size[1], image.size[0], 4)
    finally:
        bpy.data.images.remove(image)
