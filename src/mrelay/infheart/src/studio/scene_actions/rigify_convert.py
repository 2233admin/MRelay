"""Turn a Tripo biped rig into a Rigify control rig that deforms the same mesh.

Tripo names its biped joints the same way on every result. Their heads place a Rigify human
metarig, Rigify generates the control rig, and the mesh is rebound to the generated deform
(``DEF-``) bones with its Tripo weights carried over unchanged. Twist and corrective bones
carry no weight on Tripo results; any they do carry goes to the segment they sit in.
"""
from __future__ import annotations

from collections.abc import Iterable

import addon_utils
import bpy
from mathutils import Vector

from ..core.asset_origin import read_asset_origin, write_asset_origin
from ..core.exception import TranslatableParameterValidationException

RIGIFY_ADDON = "rigify"
_SIDES = ("L", "R")
_FINGERS = (("thumb", "Thumb"), ("f_index", "Index"), ("f_middle", "Mid"), ("f_ring", "Ring"), ("f_pinky", "Pinky"))
_PALMS = {"f_index": "palm.01", "f_middle": "palm.02", "f_ring": "palm.03", "f_pinky": "palm.04"}
# Rigify spine bones and the Tripo joint each one starts at.
_SPINE = (("spine", "Pelvis"), ("spine.001", "Waist"), ("spine.002", "Spine01"), ("spine.003", "Spine02"),
          ("spine.004", "NeckTwist01"), ("spine.005", "NeckTwist02"), ("spine.006", "Head"))
_HEAD_GROUPS = ("Head", "FacialBone", "L_Eye", "R_Eye")
_FOOT_GROUPS = ("Foot", "ToeBase")


def _side_joints(side: str) -> tuple[str, ...]:
    limbs = ("Clavicle", "Upperarm", "Forearm", "Hand", "Thigh", "Calf", "Foot", "ToeBase")
    fingers = tuple(f"{name}{index}" for _key, name in _FINGERS for index in (1, 2, 3))
    return tuple(f"{side}_{name}" for name in (*limbs, *fingers))


REQUIRED_JOINTS = frozenset((*(joint for _bone, joint in _SPINE), *_side_joints("L"), *_side_joints("R")))


def _weight_targets() -> dict[str, str]:
    """Each Tripo vertex group and the Rigify deform bone that takes over its weights."""
    targets = {"BoneRoot": "DEF-spine", "Hip": "DEF-spine"}
    for bone, joint in _SPINE:
        targets[joint] = "DEF-" + bone
    for name in _HEAD_GROUPS:
        targets[name] = "DEF-spine.006"
    for side in _SIDES:
        segments = {
            "Clavicle": "shoulder", "Upperarm": "upper_arm", "UpperarmTwist01": "upper_arm.{s}.001",
            "UpperarmTwist02": "upper_arm.{s}.001", "ElbowShareBone": "forearm", "Forearm": "forearm",
            "ForearmTwist01": "forearm.{s}.001", "ForearmTwist02": "forearm.{s}.001", "Hand": "hand",
            "Thigh": "thigh", "ThighTwist01": "thigh.{s}.001", "ThighTwist02": "thigh.{s}.001",
            "KneeShareBone": "shin", "Calf": "shin", "CalfTwist01": "shin.{s}.001", "CalfTwist02": "shin.{s}.001",
            "Foot": "foot", "ToeBase": "toe",
        }
        for joint, bone in segments.items():
            name = bone.format(s=side) if "{s}" in bone else f"{bone}.{side}"
            targets[f"{side}_{joint}"] = "DEF-" + name
        for key, name in _FINGERS:
            for index in (1, 2, 3):
                targets[f"{side}_{name}{index}"] = f"DEF-{key}.0{index}.{side}"
    return targets


WEIGHT_TARGETS = _weight_targets()


def is_tripo_biped(obj: bpy.types.Object) -> bool:
    return obj.type == "ARMATURE" and REQUIRED_JOINTS.issubset(obj.data.bones.keys())


def tripo_biped_armature(objects: Iterable[bpy.types.Object]) -> bpy.types.Object | None:
    """The Tripo biped rig among the objects: an armature itself, one inside them, or one a mesh is bound to."""
    for obj in objects:
        candidates = (obj, obj.find_armature(), *obj.children_recursive) if obj.type == "MESH" else (
            obj, *obj.children_recursive)
        for candidate in candidates:
            if candidate is not None and is_tripo_biped(candidate):
                return candidate
    return None


def _bound_meshes(armature: bpy.types.Object) -> list[bpy.types.Object]:
    return [obj for obj in bpy.data.objects if obj.type == "MESH"
            and any(mod.type == "ARMATURE" and mod.object is armature for mod in obj.modifiers)]


def _group_extent(meshes: list[bpy.types.Object], armature: bpy.types.Object, names: Iterable[str],
                  lowest: bool) -> float | None:
    """The highest (or lowest) armature-space Z of the vertices these groups mostly drive."""
    wanted = set(names)
    best: float | None = None
    to_armature = armature.matrix_world.inverted()
    for mesh in meshes:
        indices = {group.index for group in mesh.vertex_groups if group.name in wanted}
        if not indices:
            continue
        matrix = to_armature @ mesh.matrix_world
        for vertex in mesh.data.vertices:
            if sum(entry.weight for entry in vertex.groups if entry.group in indices) < 0.5:
                continue
            z = (matrix @ vertex.co).z
            if best is None or (z < best if lowest else z > best):
                best = z
    return best


def _front(armature: bpy.types.Object) -> Vector:
    """The character's horizontal front in armature space, read from its feet; Rigify's -Y by default."""
    bones = armature.data.bones
    front = Vector()
    for side in _SIDES:
        front += bones[f"{side}_ToeBase"].head_local - bones[f"{side}_Foot"].head_local
    front.z = 0.0
    return front.normalized() if front.length > 1e-6 else Vector((0.0, -1.0, 0.0))


def _layout(armature: bpy.types.Object, meshes: list[bpy.types.Object],
            front: Vector) -> dict[str, tuple[Vector, Vector]]:
    """Armature-space head and tail for every metarig bone the conversion keeps."""
    bones = armature.data.bones

    def joint(name: str) -> Vector:
        return bones[name].head_local.copy()

    def bent(start: Vector, middle: Vector, end: Vector, direction: Vector) -> Vector:
        # Rigify IK needs a bend to know which way a limb folds; Tripo limbs are often dead straight.
        return middle + direction * ((middle - start).length + (end - middle).length) * 0.03

    layout: dict[str, tuple[Vector, Vector]] = {}
    for (bone, start), (_next_bone, end) in zip(_SPINE, _SPINE[1:]):
        layout[bone] = (joint(start), joint(end))
    head = joint("Head")
    neck = (head - joint("NeckTwist01")).length
    top = _group_extent(meshes, armature, _HEAD_GROUPS, lowest=False)
    layout["spine.006"] = (head, Vector((head.x, head.y, top if top is not None and top > head.z + 1e-4
                                        else head.z + max(neck, 1e-3) * 2.5)))
    for side in _SIDES:
        def at(name: str) -> Vector:
            return joint(f"{side}_{name}")

        layout[f"shoulder.{side}"] = (at("Clavicle"), at("Upperarm"))
        elbow = bent(at("Upperarm"), at("Forearm"), at("Hand"), -front)
        layout[f"upper_arm.{side}"] = (at("Upperarm"), elbow)
        layout[f"forearm.{side}"] = (elbow, at("Hand"))
        layout[f"hand.{side}"] = (at("Hand"), at("Hand").lerp(at("Mid1"), 0.4))
        for key, name in _FINGERS:
            first, second, third = at(f"{name}1"), at(f"{name}2"), at(f"{name}3")
            layout[f"{key}.01.{side}"] = (first, second)
            layout[f"{key}.02.{side}"] = (second, third)
            layout[f"{key}.03.{side}"] = (third, third + (third - second))
            if key in _PALMS:
                layout[f"{_PALMS[key]}.{side}"] = (at("Hand").lerp(first, 0.3), first)

        ankle, ball = at("Foot"), at("ToeBase")
        knee = bent(at("Thigh"), at("Calf"), ankle, front)
        layout[f"thigh.{side}"] = (at("Thigh"), knee)
        layout[f"shin.{side}"] = (knee, ankle)
        layout[f"foot.{side}"] = (ankle, ball)
        flat = Vector((ball.x - ankle.x, ball.y - ankle.y, 0.0))
        length = max(flat.length, 1e-3)
        forward = flat.normalized() if flat.length > 1e-6 else Vector((0.0, -1.0, 0.0))
        layout[f"toe.{side}"] = (ball, ball + forward * length * 0.5)
        ground = _group_extent(meshes, armature, (f"{side}_{name}" for name in _FOOT_GROUPS), lowest=True)
        ground = min(ground if ground is not None else ball.z, ball.z)
        heel = Vector((ankle.x, ankle.y, ground)) - forward * length * 0.2
        across = forward.cross(Vector((0.0, 0.0, 1.0))) * length * 0.3
        layout[f"heel.02.{side}"] = (heel - across, heel + across) if side == "L" else (heel + across, heel - across)
    return layout


def ensure_rigify() -> None:
    """Rigify ships with Blender but may be off; it must be registered in the preferences to load."""
    if addon_utils.check(RIGIFY_ADDON)[1]:
        return
    if addon_utils.enable(RIGIFY_ADDON, default_set=True) is None or not addon_utils.check(RIGIFY_ADDON)[1]:
        raise TranslatableParameterValidationException("Could not turn on the Rigify add-on")


def _relink(obj: bpy.types.Object, collections: tuple[bpy.types.Collection, ...]) -> None:
    if not collections:
        return
    for collection in tuple(obj.users_collection):
        if collection not in collections:
            collection.objects.unlink(obj)
    for collection in collections:
        if obj.name not in collection.objects:
            collection.objects.link(obj)


def _build_metarig(context: bpy.types.Context, armature: bpy.types.Object,
                   layout: dict[str, tuple[Vector, Vector]], front: Vector) -> bpy.types.Object:
    bpy.ops.object.armature_human_metarig_add()
    metarig = context.view_layer.objects.active
    if metarig is None or metarig.type != "ARMATURE":
        raise TranslatableParameterValidationException("Could not create the Rigify metarig")
    metarig.name = f"{armature.name}_metarig"
    metarig.matrix_world = armature.matrix_world
    _relink(metarig, tuple(armature.users_collection))
    # Metarig rolls assume a -Y front; turn them with the character so every limb folds the right way.
    turn = Vector((0.0, -1.0, 0.0)).rotation_difference(front).to_matrix()

    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = metarig.data.edit_bones
        for bone in [bone for bone in edit_bones if bone.name not in layout]:
            edit_bones.remove(bone)
        rolls = {bone.name: turn @ bone.z_axis for bone in edit_bones}
        connected = {bone.name: bone.use_connect for bone in edit_bones}
        # A connected child drags its parent's tail along; free every bone while the joints move.
        for bone in edit_bones:
            bone.use_connect = False
        for name, (head, tail) in layout.items():
            bone = edit_bones[name]
            bone.head, bone.tail = head, tail
        for name, axis in rolls.items():
            edit_bones[name].align_roll(axis)
        # The layout keeps every connected child's head on its parent's tail, so reconnecting moves nothing.
        for name, value in connected.items():
            edit_bones[name].use_connect = value
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    return metarig


def _generate(context: bpy.types.Context, metarig: bpy.types.Object) -> bpy.types.Object:
    view_layer = context.view_layer
    for obj in tuple(context.selected_objects):
        obj.select_set(False)
    metarig.select_set(True)
    view_layer.objects.active = metarig
    bpy.ops.pose.rigify_generate()
    rig = metarig.data.rigify_target_rig
    if rig is None:
        raise TranslatableParameterValidationException("Rigify could not generate the rig")
    return rig


def _rebind(mesh: bpy.types.Object, armature: bpy.types.Object, rig: bpy.types.Object) -> None:
    """Hand the mesh's Tripo weights to the Rigify deform bones and deform it with the new rig."""
    by_index = {group.index: WEIGHT_TARGETS.get(group.name, "") for group in mesh.vertex_groups}
    deform = {name for name in set(by_index.values()) if name}
    targets = {name: mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name) for name in sorted(deform)}
    weights: dict[str, dict[int, float]] = {name: {} for name in targets}
    for vertex in mesh.data.vertices:
        for entry in vertex.groups:
            name = by_index.get(entry.group, "")
            if name and entry.weight > 0.0:
                bucket = weights[name]
                bucket[vertex.index] = bucket.get(vertex.index, 0.0) + entry.weight
    for group in [group for group in mesh.vertex_groups if WEIGHT_TARGETS.get(group.name)]:
        mesh.vertex_groups.remove(group)
    for name, values in weights.items():
        group = mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name)
        for index, weight in values.items():
            group.add([index], min(weight, 1.0), "REPLACE")
    for modifier in mesh.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is armature:
            modifier.object = rig


def convert_to_rigify(context: bpy.types.Context, armature: bpy.types.Object) -> bpy.types.Object:
    """Replace a Tripo biped armature with a generated Rigify rig; returns the rig, selected and active.

    Pushes no undo step: an operator gets one from its UNDO option, other callers push their own.
    """
    if context.mode != "OBJECT":
        raise TranslatableParameterValidationException("Switch to Object Mode first")
    if not is_tripo_biped(armature):
        raise TranslatableParameterValidationException("Select a biped rig from automatic rigging")
    ensure_rigify()
    meshes = _bound_meshes(armature)
    front = _front(armature)
    layout = _layout(armature, meshes, front)
    metarig = _build_metarig(context, armature, layout, front)
    rig = _generate(context, metarig)
    rig.name = f"{armature.name}_rig"
    # Rigify builds the bones in metarig space but leaves a new rig object where it was created.
    rig.matrix_world = metarig.matrix_world
    _relink(rig, tuple(armature.users_collection))
    missing = sorted({name for name in WEIGHT_TARGETS.values() if name not in rig.data.bones})
    if missing:
        raise TranslatableParameterValidationException("Rigify did not create the expected deform bones")

    for mesh in meshes:
        _rebind(mesh, armature, rig)
    for child in tuple(armature.children):
        world = child.matrix_world.copy()
        child.parent = rig
        child.matrix_world = world
    origin = read_asset_origin(armature)
    if origin is not None:
        write_asset_origin(rig, origin, recursive=False)
    bpy.data.objects.remove(armature)

    view_layer = context.view_layer
    metarig.hide_set(True, view_layer=view_layer)
    metarig.hide_render = True
    for obj in tuple(context.selected_objects):
        obj.select_set(False)
    rig.select_set(True, view_layer=view_layer)
    view_layer.objects.active = rig
    view_layer.update()
    return rig
