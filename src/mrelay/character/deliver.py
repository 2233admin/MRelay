# SPDX-License-Identifier: GPL-3.0-only
"""A bound character as FBX, USD or glTF: finished meshes, one skeleton, weights and shape keys."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..delivery import logic as delivery
from . import metahuman
from .ops import _LABEL, _neutral, _parts

FORMATS = ("fbx", "usdc", "usda", "glb")


def _points(mesh):
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _finished(ctx, obj, place):
    """(mesh, shapes) where `place` puts the world, with every modifier but the armature applied. Weights stay on the mesh."""
    keys = list(obj.data.shape_keys.key_blocks[1:]) if obj.data.shape_keys else []
    rigs = [(m, m.show_viewport) for m in obj.modifiers if m.type == "ARMATURE"]
    before = [(k, k.value) for k in keys]

    def evaluated():
        ctx.view_layer.update()
        graph = ctx.evaluated_depsgraph_get()
        return obj.evaluated_get(graph), graph

    try:
        for modifier, _ in rigs:
            modifier.show_viewport = False
        for key in keys:
            key.value = 0
        source, graph = evaluated()
        mesh = bpy.data.meshes.new_from_object(source, preserve_all_data_layers=True, depsgraph=graph)
        rest = _points(mesh)
        shapes = {}
        for key in keys:
            key.value = 1
            source, _ = evaluated()
            shapes[key.name] = _points(source.to_mesh()) - rest
            source.to_mesh_clear()
            key.value = 0
    finally:
        for key, value in before:
            key.value = value
        for modifier, value in rigs:
            modifier.show_viewport = value
        ctx.view_layer.update()
    world = place @ obj.matrix_world
    mesh.transform(world)
    if world.is_negative:
        mesh.flip_normals()
    turn = np.array(world.to_3x3()).T
    return mesh, {k: x @ turn for k, x in shapes.items()}


def _copy(ctx, scene, obj, start, rig, twin, place):
    bones = {b.name for b in rig.data.bones}
    mesh, shapes = _finished(ctx, obj, place)
    made = bpy.data.objects.new(obj.name[len(start) :], mesh)
    scene.collection.objects.link(made)
    if not made.vertex_groups:
        for group in obj.vertex_groups:
            made.vertex_groups.new(name=group.name)
    if obj.parent_type == "BONE":  # rigs in the doll's own names
        made.vertex_groups.clear()
        made.vertex_groups.new(name=obj.parent_bone).add(range(len(mesh.vertices)), 1.0, "REPLACE")
    for group in [g for g in made.vertex_groups if g.name not in bones]:
        made.vertex_groups.remove(group)
    rest = _points(mesh)
    named = [x for key, offset in shapes.items() for x in metahuman.split(key, rest[:, 0], offset)]
    if named:
        made.shape_key_add(name="Basis")
    for control, moved in named:
        key = made.shape_key_add(name=control.removeprefix(metahuman.PREFIX), from_mix=False)
        key.value = 0  # a new key starts fully on
        key.data.foreach_set("co", (rest + moved).astype(np.float32).ravel())
    made.parent = twin
    made.modifiers.new("Rig", "ARMATURE").object = twin
    return made


def _save(path, kind, animation):
    if kind == "fbx":
        return bpy.ops.export_scene.fbx(
            filepath=str(path),
            object_types={"ARMATURE", "MESH"},
            use_mesh_modifiers=False,  # they are applied already; with them on, Blender drops the shape keys
            mesh_smooth_type="FACE",
            add_leaf_bones=False,
            bake_anim=animation,
            bake_anim_use_all_actions=False,
            bake_anim_use_nla_strips=False,
            apply_scale_options="FBX_SCALE_UNITS",
            path_mode="COPY",
            embed_textures=True,
        )
    if kind == "glb":
        return bpy.ops.export_scene.gltf(
            filepath=str(path),
            export_format="GLB",
            use_active_scene=True,
            export_animations=animation,
            export_skins=True,
            export_morph=True,
        )
    return bpy.ops.wm.usd_export(
        filepath=str(path),
        check_existing=False,
        export_animation=animation,
        export_armatures=True,
        export_shapekeys=True,
        only_deform_bones=False,
        generate_preview_surface=True,
        export_textures_mode="NEW",
        relative_paths=True,
        convert_world_material=False,
    )


def _deliver(ctx, v):
    if ctx.mode != "OBJECT":
        raise ValueError("请切回物体模式")
    parts, start = _parts(ctx, v["label"])
    rig = bpy.data.objects.get(f"{start}Doll.Rig")
    if rig is None:
        raise ValueError("先用 character.rig 绑定")
    with _neutral(ctx, rig) as place:
        return _export(ctx, v, parts, start, rig, place)


def _export(ctx, v, parts, start, rig, place):
    sources = [o for o in parts.values() if not o.hide_render]
    kind = v["format"]
    batch = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
    parent = prefs.project_root() / "exchange" / "Character"
    folder = parent / (batch + ".partial")
    folder.mkdir(parents=True)
    path = folder / f"{v['label'] or 'Doll'}.{kind}"
    window, home = ctx.window, ctx.scene
    scene = bpy.data.scenes.new("mrelay_deliver")
    for name in ("system", "scale_length", "length_unit"):
        setattr(scene.unit_settings, name, getattr(home.unit_settings, name))
    scene.render.fps, scene.render.fps_base = home.render.fps, home.render.fps_base
    scene.frame_start, scene.frame_end = home.frame_start, home.frame_end
    # Exporters write object names, so the copies borrow the plain ones. Unreal takes an object called Armature
    # as the skeleton itself; any other name would become one more bone above root.
    wanted = {o.name[len(start) :] for o in sources} | {"Armature"}
    borrowed = [(o, o.name) for o in bpy.data.objects if o.name in wanted]
    made, twin = [], None
    data = []
    try:
        for i, (obj, _) in enumerate(borrowed):
            obj.name = f"mrelay_away_{i}"
        plain = {o: n for o, n in borrowed}
        twin = rig.copy()
        twin.data = rig.data.copy()
        data.append(twin.data)
        twin.name = "Armature"
        twin.data.name = "Skeleton"
        twin.parent = None
        twin.data.transform(place @ rig.matrix_world)
        twin.data.pose_position = "POSE"
        twin.matrix_world = Matrix.Identity(4)
        if not v["animation"]:
            twin.animation_data_clear()
            for bone in twin.pose.bones:
                bone.matrix_basis.identity()
        scene.collection.objects.link(twin)
        for obj in sources:
            copy = _copy(ctx, scene, obj, start, rig, twin, place)
            copy.name = plain.get(obj, obj.name)[len(start) :]
            made.append(copy)
            data.append(copy.data)
        window.scene = scene
        with bpy.context.temp_override(window=window, scene=scene, view_layer=scene.view_layers[0]):
            for copy in made:  # Unreal and most engines read eight influences
                with bpy.context.temp_override(object=copy, active_object=copy, selected_objects=[copy]):
                    bpy.ops.object.vertex_group_limit_total(
                        group_select_mode="ALL", limit=metahuman.MAX_INFLUENCES
                    )
                    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
            status = _save(path, kind, v["animation"])
        shapes = sorted({k.name for o in made if o.data.shape_keys for k in o.data.shape_keys.key_blocks[1:]})
        count, joints = len(made), len(twin.data.bones)
    finally:
        window.scene = home
        for obj in [*made, twin]:
            if obj is not None:
                bpy.data.objects.remove(obj)
        for block in data:
            (bpy.data.meshes if isinstance(block, bpy.types.Mesh) else bpy.data.armatures).remove(block)
        bpy.data.scenes.remove(scene)
        for obj, name in borrowed:
            obj.name = name
    if status != {"FINISHED"} or not path.is_file() or not path.stat().st_size:
        raise ValueError("没有导出文件")
    info = {"file": path.name, "format": kind, "meshes": count, "joints": joints, "shapes": shapes}
    note = ""
    if kind.startswith("usd"):
        try:
            delivery.share_blend_shapes(path)
        except ImportError:
            note = "；这个环境没有 USD 库，不同网格上的同名表情会带序号"
    delivery.write_manifest(
        folder, {"version": 1, "target": "Character", "blender": bpy.app.version_string, **info}
    )
    delivery.read_back(folder)
    folder.rename(parent / batch)
    out = parent / batch / path.name
    message = f"{path.name}：{joints} 根骨骼，{count} 件网格，{len(shapes)} 个表情{note}"
    return Result(True, message, {**info, "path": str(out)})


REGISTRY.add(
    Operation(
        id="character.deliver",
        label="交付绑定角色",
        description="Export the bound character for other tools as fbx, usdc, usda or glb: finished meshes, one skeleton, "
        "skin weights and shape keys in MetaHuman names. For a DNA file use character.dna_export.",
        params=(
            Param("format", "enum", "格式", default="fbx", choices=FORMATS),
            Param("animation", "bool", "带上骨架动画", default=False),
            _LABEL,
        ),
        run=_deliver,
        effect="writes_files",
        undo=False,
    )
)
