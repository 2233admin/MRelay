# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path

import bpy

from . import vendor
from .vendor import auto_load, handlers
from .vendor.core import pmx
from .vendor.core.model import FnModel as FnModel
from .vendor.core.model import Model as Model
from .vendor.core.pmd.importer import import_pmd_to_pmx
from .vendor.core.pmx.importer import PMXImporter

_registered = []
_owned = False


def register():
    global _owned
    if _registered:
        return
    _owned = not hasattr(bpy.types.Object, "mmd_root")
    if auto_load.modules is None:
        auto_load.init(vendor.__name__)
    try:
        for cls in auto_load.ordered_classes:
            if issubclass(cls, bpy.types.PropertyGroup):
                if not _owned:
                    continue
            elif not (
                issubclass(cls, bpy.types.Operator)
                and cls.bl_idname
                in {
                    "mrmmd.apply_additional_transform",
                    "mrmmd.clean_additional_transform",
                    "mrmmd.reset_object_visibility",
                    "mrmmd.apply_bone_morph",
                    "mrmmd.fix_bone_order",
                }
            ):
                continue
            bpy.utils.register_class(cls)
            _registered.append(cls)
        if _owned:
            handlers.MMDHanders.register()
    except Exception:
        for cls in reversed(_registered):
            bpy.utils.unregister_class(cls)
        _registered.clear()
        raise


def unregister():
    if _owned and _registered:
        handlers.MMDHanders.unregister()
    while _registered:
        bpy.utils.unregister_class(_registered.pop())


def read(path, notes):
    if path.suffix.lower() == ".pmd":
        return import_pmd_to_pmx(str(path))
    with pmx.FileReadStream(str(path)) as stream:
        header = pmx.Header()
        header.load(stream)
        stream.setHeader(header)
        data = pmx.Model()
        data.load(stream)
        if header.version > 2.05:
            from .pmx21 import soft_bodies

            data.extensions = dict(
                soft=soft_bodies(stream),
                qdef=[i for i, v in enumerate(data.vertices) if getattr(v.weight, "qdef", False)],
                flips=getattr(stream, "flips", {}),
                impulses=getattr(stream, "impulses", {}),
            )
            data.extensions["names"] = [m.name for m in data.morphs]

            if any(j.mode for j in data.joints):
                notes.append("已映射 Blender 扩展关节，轴向可能需调整")
        return data


def model(path, notes, physics=True):
    data = read(path, notes)
    missing = [tex for tex in data.textures if tex.path and not Path(tex.path).is_file()]
    if missing:
        wanted = {Path(tex.path).name.casefold() for tex in missing}
        candidates = {}
        # Restrict recovery to sibling files and one level of model subfolders.
        for pat in ("*", "*/*"):
            for f in path.parent.glob(pat):
                if f.name.casefold() in wanted and f.is_file():
                    candidates.setdefault(f.name.casefold(), []).append(f)
        lost = 0
        for tex in missing:
            found = candidates.get(Path(tex.path).name.casefold(), [])
            if len(found) == 1:
                tex.path = str(found[0])
            else:
                lost += 1
        if lost:
            notes.append(f"{lost} 个贴图路径未匹配")
    if not data.bones and data.vertices:
        # Some static exports even carry invalid indices into an empty skeleton.
        dummy = pmx.Bone()
        dummy.name = "全ての親"
        dummy.location = [0.0, 0.0, 0.0]
        dummy.parent = -1
        dummy.displayConnection = [0.0, 1.0, 0.0]
        data.bones.append(dummy)
        for vertex in data.vertices:
            vertex.weight = pmx.BoneWeight()
            vertex.weight.bones = [0]
    types = {"MESH", "ARMATURE", "MORPHS", "DISPLAY"}
    if physics and data.rigids:
        types.add("PHYSICS")
    PMXImporter().execute(
        filepath=str(path),
        pmx=data,
        types=types,
        scale=0.08,
        clean_model=not hasattr(data, "extensions"),
        fix_ik_links=True,
        fix_bone_order=False,
    )
    root = bpy.context.active_object
    assert root.mmd_type == "ROOT"
    root["mr_source"] = str(path)
    from .pmx21 import store

    store(root, data)
    return root
