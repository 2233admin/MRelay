# SPDX-License-Identifier: GPL-3.0-only
"""Toon pipeline operations: one-step look, key light, eyes through bangs, fur, post, and undoing it all."""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Color, Matrix, Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import face_sdf, toon, toon_balls, toon_code, toon_lines, toon_mtlx, toon_nodes, toon_pack

SUN = "MRelay · NPR 主光"
RIM = "MRelay · NPR 轮廓光"
WORLD = "MRelay · NPR 背景"
OUTLINE = toon_nodes.OUTLINE
# Kept on ids so the original look comes back.
SOURCE, PART, NODE = "mrelay_npr_source", "mrelay_npr_part", "MRelay NPR"
SAVED = "mrelay_npr_saved"
TAKEN_SUN = "mrelay_npr_taken_sun"  # the key light before a stored set of lights moved it; empty: none
OWN = "mrelay_npr_own"
COMPOSITED = "mrelay_npr_composited"  # was the compositor on before toon_post
STYLE = "mrelay_npr_style"
UNLINKED = "mrelay_npr_slots"  # slots _show took off a shared mesh
VIEW = "mrelay_npr_view"  # the scene's colour management was set by toon_color
PAINTED = ("Base Color", "Normal", "Emission", "Alpha", "Metal", "Roughness")  # inputs a texture may feed
# What has material slots. Outline, fur and see-through eyes work on mesh points and need a mesh.
MAPS = ("Matcap", "Face Map", "Face Map Flipped")  # inputs toon_maps feeds
BARE = "mrelay_npr_bare"  # on a second image: the one it shows without its alpha
BACKS = "mrelay_npr_backs"  # toon_apply hides the backs of this material
QUALITY = "mrelay_npr_quality"  # the render settings before toon_quality
SET_BACK = 4.0  # how many widths the hull of the line stands back
LUMA = np.array((0.2126, 0.7152, 0.0722))  # how bright linear Rec.709 looks
HEAD = "mrelay_npr_head"  # an empty that turns with this bone
HEAD_BONES = ("head", "頭", "头", "j_bip_c_head", "bip001 head")
RESTED = "mrelay_npr_rested"  # had the object its rest positions before toon_apply
SHAPES = ("MESH", "CURVE", "SURFACE", "FONT", "META")
LINE = {"taper": 0.7, "light": 0.35, "distance": 0.0}


def _targets(ctx, names: str, types=("MESH",)):
    if names.strip():
        found = []
        for name in (n.strip() for n in names.split(",")):
            obj = ctx.scene.objects.get(name)
            if obj is None:
                raise ValueError(f"当前场景里没有物体 {name}")
            found.append(obj)
    else:
        found = list(ctx.selected_objects)
    found = [o for o in found if o.type in types]
    if not found:
        raise ValueError("请选中网格物体，或在 objects 里写物体名")
    return found


def _hex(value):
    """#RRGGBB in the scene's linear colour space."""
    return toon_nodes.scene_color(toon.linear(value))


def _materials(obj):
    """What each slot really shows: a slot can be linked to the object instead of its mesh."""
    return [slot.material for slot in obj.material_slots]


def npr_node(mat):
    tree = mat.node_tree if mat else None
    return tree.nodes.get(NODE) if tree and mat.get(PART) else None


def _output(tree):
    return (
        tree.get_output_node("EEVEE")
        or tree.get_output_node("ALL")
        or tree.nodes.new("ShaderNodeOutputMaterial")
    )


def _show_core(tree, core):
    """Hands the core to the renderers: EEVEE runs it once per light, Cycles gets the one that traces rays."""
    out = _output(tree)
    out.target = "EEVEE"
    tree.links.new(core.outputs["Shader"], out.inputs["Surface"])
    traced = tree.get_output_node("CYCLES")
    if traced is None or traced == out:
        traced = tree.nodes.new("ShaderNodeOutputMaterial")
        traced.target = "CYCLES"
        traced.location = (out.location.x, out.location.y - 180)
    tree.links.new(core.outputs["Traced"], traced.inputs["Surface"])


def _carry(tree, source, target):
    """Feeds target what source was fed: the same link or the same value."""
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, target)
    elif target.type == "RGBA":
        target.default_value = (*tuple(source.default_value)[:3], 1.0)
    else:
        target.default_value = source.default_value


def _convert(source, part):
    """A copy of the material with the toon core on its output. The old nodes stay, textures included."""
    mat = source.copy() if source else bpy.data.materials.new("NPR")
    mat.name = f"NPR·{source.name if source else part}"
    mat[PART] = part
    if source:
        mat[SOURCE] = source
    tree = mat.node_tree
    out = _output(tree)
    surface = out.inputs["Surface"]
    old = surface.links[0].from_node if surface.is_linked else None
    core = tree.nodes.new("ShaderNodeGroup")
    core.name = core.label = NODE
    core.node_tree = toon_nodes.core_group()
    core.location = (out.location.x - 220, out.location.y - 260)
    known = True
    if old is not None and old.type == "BSDF_PRINCIPLED":
        _carry(tree, old.inputs["Base Color"], core.inputs["Base Color"])
        _carry(tree, old.inputs["Alpha"], core.inputs["Alpha"])
        strength = old.inputs["Emission Strength"]
        if strength.is_linked or strength.default_value > 0:
            scale = tree.nodes.new("ShaderNodeVectorMath")
            scale.operation = "SCALE"
            _carry(tree, strength, scale.inputs["Scale"])
            color = old.inputs["Emission Color"]
            if color.is_linked:
                tree.links.new(color.links[0].from_socket, scale.inputs[0])
            else:
                scale.inputs[0].default_value = tuple(color.default_value)[:3]
            tree.links.new(scale.outputs[0], core.inputs["Emission"])
        normal = old.inputs["Normal"]
    else:
        slot = next((s for s in old.inputs if s.type == "RGBA"), None) if old else None
        if slot is not None:
            _carry(tree, slot, core.inputs["Base Color"])
        elif source:
            known = False
            core.inputs["Base Color"].default_value = (*tuple(source.diffuse_color)[:3], 1.0)
        normal = old.inputs.get("Normal") if old else None
    if normal is not None and normal.is_linked:
        tree.links.new(normal.links[0].from_socket, core.inputs["Normal"])
    else:
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        geometry.location = (core.location.x - 220, core.location.y - 300)
        tree.links.new(geometry.outputs["Normal"], core.inputs["Normal"])
    _show_core(tree, core)
    return mat, known


def _alphas(image):
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(image.size[1], image.size[0], -1)[..., 3]


def _bare_color(mat):
    """Shows the painted colour where the picture's alpha is low but the material does not use that alpha.

    Blender darkens such places to black. For hair, where the alpha often says where eyes show, and for
    packs, which name what every channel is. Elsewhere it may be the holes of lace: that stays as it was.
    """
    node = _image_node(npr_node(mat).inputs["Base Color"])
    if node is None or node.outputs["Alpha"].is_linked or node.image.alpha_mode not in ("STRAIGHT", "PREMUL"):
        return
    image = node.image
    if image.channels != 4 or not len(image.pixels) or _alphas(image).min() > 0.99:
        return
    bare = next((i for i in bpy.data.images if i.get(BARE) == image), None)
    if bare is None:  # a second image: the original material keeps its own look
        bare = image.copy()
        bare.name, bare[BARE] = f"{image.name} 颜色", image
        bare.alpha_mode = "CHANNEL_PACKED"
    node.image = bare


def _upgrade(tree, core):
    """Puts a core made by an older MRelay on the current group, with its links and values."""
    group = toon_nodes.core_group()
    if core.node_tree == group:
        return
    links = {s.name: s.links[0].from_socket for s in core.inputs if s.is_linked}
    values = {
        s.name: s.default_value if s.type == "VALUE" else tuple(s.default_value)
        for s in core.inputs
        if s.type != "CLOSURE"
    }
    core.node_tree = group
    for socket in core.inputs:
        if socket.name in values:
            socket.default_value = values[socket.name]
        if socket.name in links:
            tree.links.new(links[socket.name], socket)
    _show_core(tree, core)


def _source_surface(mat, core):
    """Metalness and roughness as the source material has them. A metal nobody marked as one stays metal."""
    tree = mat.node_tree
    old = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if old is None:
        return
    _carry(tree, old.inputs["Roughness"], core.inputs["Roughness"])
    metallic = old.inputs["Metallic"]
    if metallic.is_linked or metallic.default_value > 0:
        _carry(tree, metallic, core.inputs["Metal"])


def _preset(mat, part, style):
    mat[PART], mat[STYLE] = part, style
    core = npr_node(mat)
    _upgrade(mat.node_tree, core)
    for name, value in toon.preset(part, style).items():
        color = core.inputs[name].type == "RGBA"
        core.inputs[name].default_value = toon_nodes.scene_color(value) if color else value
    for name in ("Metal", "Roughness"):
        if core.inputs[name].is_linked:
            mat.node_tree.links.remove(core.inputs[name].links[0])
    if style == "pbr" and part not in ("face", "eye", "brow"):
        _source_surface(mat, core)
    if style == "pbr" and part in toon.PART_RAMPS and not core.inputs["Ramp"].is_linked:
        toon_nodes.feed_ramp(mat.node_tree, core.inputs["Ramp"], _stops(toon.PART_RAMPS[part]))
    if style == "pbr" and part == "hair" and not core.inputs["Shine Ramp"].is_linked:
        toon_nodes.feed_ramp(mat.node_tree, core.inputs["Shine Ramp"], _stops("shine"))


def _hide_backs(mat, obj, index):
    """Lashes, lids and brows are thin sheets: their backs would show as dark patches on the lid.

    Only where the sheet faces forward as a whole, so one imported inside out does not vanish.
    """
    if mat.pop(BACKS, None):
        mat.use_backface_culling = False
    if mat[PART] not in ("eye", "brow") or obj.type != "MESH" or mat.use_backface_culling:
        return
    turn = obj.matrix_world.to_3x3()
    mine = [p for p in obj.data.polygons if len(obj.data.materials) < 2 or p.material_index == index]
    ahead = sum(p.area for p in mine if (turn @ p.normal).y < 0)
    if ahead > 0.6 * sum(p.area for p in mine):
        mat.use_backface_culling = mat[BACKS] = True


def _stops(name):
    return [(place, toon.linear(color)) for place, color in toon.RAMPS[name]]


def _slot_center(obj, index):
    """Middle of the faces on one slot, in object space: the ball the face normals follow."""
    mesh = obj.data
    if obj.type == "MESH" and len(mesh.materials) > 1 and mesh.polygons:
        used = {v for p in mesh.polygons if p.material_index == index for v in p.vertices}
        points = face_sdf.vertices(mesh)[sorted(used)].tolist()
    else:
        points = [Vector(c) for c in obj.bound_box]
    if not points:
        points = [Vector(c) for c in obj.bound_box]
    data = np.array([tuple(p) for p in points])
    center = (data.min(axis=0) + data.max(axis=0)) / 2
    # A half head finished by a mirror has its middle on the mirror plane.
    for mod in obj.modifiers:
        if mod.type == "MIRROR" and mod.mirror_object is None:
            for axis in range(3):
                if mod.use_axis[axis]:
                    center[axis] = 0.0
    return tuple(center)


def _face(scene, objects=()):
    """The mesh named like a face, the given objects first; None without one.

    Of several the largest: teeth and lashes often carry the word too.
    """
    for some in (objects, scene.objects):
        named = [o for o in some if o.type == "MESH" and toon.detect_part(o.name) == "face"]
        if named:
            return max(named, key=lambda o: o.dimensions.length)
    return None


def _on_face(part, face):
    """Whether this is a small mesh that lies on the face: lashes, brows. Not the face of somebody else."""
    boxes = []
    for obj in (part, face):
        corners = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
        boxes.append((corners.min(0), corners.max(0)))
    (low, high), (least, most) = boxes
    room = 0.15 * (most - least).max()
    areas = [sum(p.area for p in o.data.polygons) * _scale(o) ** 2 for o in (part, face)]
    return bool((low > least - room).all() and (high < most + room).all() and areas[0] < 0.5 * areas[1])


def _shown_uv(mesh):
    return next((u for u in mesh.uv_layers if u.active_render), mesh.uv_layers[0])


def _at_corners(obj, index, pixels):
    """What a picture, rows from the bottom, shows at one corner of every face of a slot."""
    mesh, (high, wide) = obj.data, pixels.shape[:2]
    first, slot = np.empty(len(mesh.polygons), np.int32), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", first)
    mesh.polygons.foreach_get("material_index", slot)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    _shown_uv(mesh).uv.foreach_get("vector", uv)
    mine = first[slot == index] if len(mesh.materials) > 1 else first
    at = np.nan_to_num(uv.reshape(-1, 2)[mine]) % 1.0
    return pixels[(at[:, 1] * (high - 1)).astype(int), (at[:, 0] * (wide - 1)).astype(int)]


def _face_picture(core):
    """The picture behind Face Map and its channels, wired as _feed_map or _mean leave it; else None."""
    socket = core.inputs["Face Map"]
    source = socket.links[0].from_socket if socket.is_linked else None
    if source is None:
        return None
    outs = [source]
    if source.node.type == "MIX":
        if not all(source.node.inputs[k].is_linked for k in (2, 3)):
            return None
        outs = [source.node.inputs[k].links[0].from_socket for k in (2, 3)]
    pictures, channels = set(), ""
    for out in outs:
        node, name = out.node, out.name
        if node.type == "SEPARATE_COLOR" and node.inputs[0].is_linked:
            channels += {"Red": "r", "Green": "g", "Blue": "b"}[name]
            node = node.inputs[0].links[0].from_node
        else:
            channels += "a" if name == "Alpha" else "r"
        if node.type != "TEX_IMAGE" or not node.image or not len(node.image.pixels):
            return None
        pictures.add(node.image)
    return (pictures.pop(), channels) if len(pictures) == 1 else None


def _face_side(objects, mats):
    """Whether a face shadow picture was drawn for a light at the left or at the right of the face.

    Both are about. The half that stays lit longest is the one beside the light, so the brighter half tells.
    Only mats are looked at. Meshes that lay the same picture on the same way round are taken as one face.
    """
    seen = {}
    for obj in objects:
        if obj.type != "MESH" or not obj.data.uv_layers or not obj.data.polygons:
            continue
        for index, mat in enumerate(_materials(obj)):
            core = npr_node(mat) if mat in mats else None
            found = _face_picture(core) if core else None
            if found is None:
                continue
            image, channels = found
            pixels = np.empty(len(image.pixels), np.float32)
            image.pixels.foreach_get(pixels)
            pixels = pixels.reshape(image.size[1], image.size[0], -1)
            values = pixels[..., ["rgba".index(c) for c in channels]].mean(axis=2)
            run = np.broadcast_to(np.linspace(0.0, 1.0, 256), (2, 256))  # shows how far along the picture
            polygons = [p for p in obj.data.polygons if len(_materials(obj)) < 2 or p.material_index == index]
            across = np.array([p.center.x for p in polygons]) - core.inputs["Head Center"].default_value[0]
            weight = np.array([p.area for p in polygons]) * (np.array([p.normal.y for p in polygons]) < 0)
            if not weight.any():
                continue
            shown, along = _at_corners(obj, index, values), _at_corners(obj, index, run)
            middle = [np.average(v, weights=weight) for v in (along, across)]
            way = np.sum((along - middle[0]) * (across - middle[1]) * weight) < 0
            seen.setdefault((image, channels, bool(way)), []).append((core, shown, across, weight))
    for found in seen.values():
        shown, across, weight = (np.concatenate(column) for column in list(zip(*found, strict=True))[1:])
        lean = np.sum((shown - np.average(shown, weights=weight)) * across * weight)
        for core, *_ in found:
            core.inputs["Face Map Mirrored"].default_value = float(lean < 0)


def _clear_area(obj, index, alphas):
    """How many triangles' worth of a slot shows the see-through part of a picture, looked up all over."""
    mesh, (high, wide) = obj.data, alphas.shape
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops, slot = np.empty(count * 3, np.int32), np.empty(count, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    mesh.loop_triangles.foreach_get("material_index", slot)
    loops = loops.reshape(-1, 3)
    if len(mesh.materials) > 1:
        loops = loops[slot == index]
    if not len(loops):
        return 0.0
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    _shown_uv(mesh).uv.foreach_get("vector", uv)
    corners = np.nan_to_num(uv.reshape(-1, 2)[loops])
    # A card of two triangles hides its hole between the corners: the fewer there are, the closer the look.
    steps = int(np.clip((400_000 / len(loops)) ** 0.5, 3, 200))
    clear = 0
    for a in range(steps + 1):
        b = np.arange(steps + 1 - a)
        share = np.stack([np.full(len(b), a), b, steps - a - b]) / steps
        at = np.einsum("kp,tkc->tpc", share, corners).reshape(-1, 2) % 1.0
        seen = alphas[(at[:, 1] * (high - 1)).astype(int), (at[:, 0] * (wide - 1)).astype(int)]
        clear += int((seen < 0.5).sum())
    return clear / ((steps + 1) * (steps + 2) / 2)


def _brightest(obj, index, mat):
    """How bright the pale parts of the base colour are where the mesh uses it, 0 to 1; None if unknown."""
    socket = npr_node(mat).inputs["Base Color"]
    if not socket.is_linked:
        return float(np.array(socket.default_value[:3]) @ LUMA)
    node = _image_node(socket)
    # Reading the pixels also loads a picture that was never shown.
    if node is None or obj.type != "MESH" or not obj.data.uv_layers or not len(node.image.pixels):
        return None
    image = node.image
    if image.channels < 3:
        return None
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    seen = _at_corners(obj, index, pixels.reshape(image.size[1], image.size[0], -1)[..., :3])
    if not len(seen):
        return None
    if not image.is_float and image.colorspace_settings.name == "sRGB":
        seen = np.where(seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4)
    return float(np.percentile(seen @ LUMA, 90))


def _set_levels(objects, mats):
    """Pictures painted dark leave room for the light; ones painted bright are nearly lit already."""
    bright = {}
    for obj in objects:
        for index, mat in enumerate(_materials(obj)):
            if mat in mats and npr_node(mat).inputs["Lit Gain"].default_value > 1.1:
                found = _brightest(obj, index, mat)
                if found is not None:  # one material may dress a white coat and black gloves
                    bright[mat] = max(found, bright.get(mat, 0.0))
    for mat, level in bright.items():
        gain = npr_node(mat).inputs["Lit Gain"]
        gain.default_value = float(np.interp(level, (0.5, 0.85), (gain.default_value, 1.1)))


def _strand_uv(obj, index):
    """1 or -1 where the locks are unwrapped along their length, roots up or down the picture; 0 if not."""
    if obj.type != "MESH" or not obj.data.uv_layers:
        return 0.0
    mesh = obj.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    corner, slot = np.empty(count * 3, np.int32), np.empty(count, np.int32)
    mesh.loop_triangles.foreach_get("loops", corner)
    mesh.loop_triangles.foreach_get("material_index", slot)
    corner = corner.reshape(-1, 3)[slot == index if len(mesh.materials) > 1 else slice(None)]
    point = face_sdf.vertices(mesh)
    vertex = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", vertex)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    layer = next((u for u in mesh.uv_layers if u.active_render), mesh.uv_layers[0])
    layer.uv.foreach_get("vector", uv)
    p, uv = point.reshape(-1, 3)[vertex[corner]], uv.reshape(-1, 2)[corner]
    a, b, d, e = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    along = (b * d[:, :1] - a * e[:, :1]) * np.sign(area)[:, None]  # where v grows on the surface
    normal = np.cross(a, b)
    size = np.linalg.norm(normal, axis=1)
    flat = normal / np.maximum(size, 1e-12)[:, None]
    up = np.array([0, 0, 1.0]) - flat * flat[:, 2:]
    scale = np.linalg.norm(along, axis=1) * np.linalg.norm(up, axis=1)
    good = (scale > 1e-12) & (area != 0)
    if not good.any():
        return 0.0
    agree = np.average((along * up).sum(1)[good] / scale[good], weights=size[good])
    return float(np.sign(agree)) if abs(agree) > 0.6 else 0.0


def _hair_center(obj, head):
    if head is not None:
        return tuple(obj.matrix_world.inverted() @ head)
    box = np.array([tuple(c) for c in obj.bound_box])
    low, high = box.min(axis=0), box.max(axis=0)
    middle = (low + high) / 2
    # Long hair hangs far below the head: half a width under the top is about the head's middle.
    middle[2] = max(middle[2], high[2] - (high[0] - low[0]) / 2)
    return tuple(middle)


def _slot_box(obj, index):
    """Lowest and highest corner of what a slot covers, in object space."""
    points = [Vector(c) for c in obj.bound_box]
    if obj.type == "MESH" and len(obj.material_slots) > 1:
        mesh = obj.data
        used = {v for p in mesh.polygons if p.material_index == index for v in p.vertices}
        points = face_sdf.vertices(mesh)[sorted(used)].tolist() or points
    return Vector(map(min, zip(*points, strict=True))), Vector(map(max, zip(*points, strict=True)))


def _head_bone(obj):
    """The armature that moves an object and its head bone."""
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.object:
            named = [b.name for b in mod.object.data.bones if b.name.lower().split(".")[-1] in HEAD_BONES]
            if named:
                return mod.object, named[0]
    return None


def _follow_head(ctx, objects, rig=None, bone=None):
    """Shading of face, hair and eyes turns with the head bone. Returns how many materials do."""
    count = 0
    for obj in objects:
        found = (rig, bone) if rig else _head_bone(obj)
        mats = [m for m in _materials(obj) if npr_node(m) and m[PART] in ("face", "hair", "eye", "brow")]
        if not found or not mats:
            continue
        arm, name = found
        # How the object stands in its armature: the bone's turn is counted from there.
        stand = (arm.matrix_world.inverted() @ obj.matrix_world).to_quaternion()
        mark = next(
            (
                c
                for c in arm.children
                if c.get(HEAD) == name and c.rotation_quaternion.rotation_difference(stand).angle < 1e-3
            ),
            None,
        )
        if mark is None:
            mark = bpy.data.objects.new(f"MRelay 头部朝向 {arm.name}", None)
            ctx.scene.collection.objects.link(mark)
            mark[HEAD] = name
            mark.hide_viewport = mark.hide_render = True
            mark.parent, mark.parent_type, mark.parent_bone = arm, "BONE", name
            hinge = arm.data.bones[name]
            # A bone's children hang from its tail.
            tail = hinge.matrix_local @ Matrix.Translation((0, hinge.length, 0))
            mark.matrix_parent_inverse = tail.inverted()
            mark.rotation_mode, mark.rotation_quaternion = "QUATERNION", stand
        for mat in mats:
            socket = npr_node(mat).inputs["Head Turn"]
            socket.driver_remove("default_value")
            for axis in range(3):
                driver = socket.driver_add("default_value", axis).driver
                driver.type = "AVERAGE"
                var = driver.variables.new()
                var.type = "TRANSFORMS"
                var.targets[0].id = mark
                var.targets[0].transform_type = f"ROT_{'XYZ'[axis]}"
                var.targets[0].rotation_mode = "XYZ"
                var.targets[0].transform_space = "WORLD_SPACE"
            npr_node(mat).inputs["Head Follow"].default_value = 1.0
            count += 1
    return count


def _head(ctx, v):
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    rig = ctx.scene.objects.get(v["armature"]) if v["armature"] else None
    if v["armature"] and (rig is None or rig.type != "ARMATURE" or v["bone"] not in rig.data.bones):
        raise ValueError(f"找不到骨架 {v['armature']} 或骨骼 {v['bone']}")
    count = _follow_head(ctx, objects, rig, v["bone"])
    if not count:
        raise ValueError("没找到头部骨骼，请写 armature 和 bone；只对脸、头发、眼睛、眉毛有效")
    return Result(True, f"{count} 个材质的明暗会跟着头转", {"materials": count})


def _outline_material(color, painted=None):
    """painted: the mesh attribute that holds the colours, instead of the one colour."""
    mat = bpy.data.materials.new(OUTLINE)
    mat.use_backface_culling = True
    mat.use_transparent_shadow = True
    tree = mat.node_tree
    tree.nodes.clear()
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.name = "color"
    glow.inputs["Color"].default_value = color
    if painted:
        own = tree.nodes.new("ShaderNodeAttribute")
        own.name, own.attribute_name = "painted", painted
        tree.links.new(own.outputs["Color"], glow.inputs["Color"])
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixShader")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    # The hull wraps the model, so it must not shadow it. Cycles does not cull: the near side is clear there.
    side = tree.nodes.new("ShaderNodeNewGeometry")
    hidden = tree.nodes.new("ShaderNodeMath")
    hidden.operation = "MAXIMUM"
    tree.links.new(path.outputs["Is Shadow Ray"], hidden.inputs[0])
    tree.links.new(side.outputs["Backfacing"], hidden.inputs[1])
    tree.links.new(hidden.outputs[0], mix.inputs[0])
    tree.links.new(glow.outputs[0], mix.inputs[1])
    tree.links.new(clear.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _strip_outline(obj):
    old = _modifier_values(obj, OUTLINE)
    if old is None:
        return
    mod, ink = obj.modifiers[OUTLINE], old["Material"]
    # Emptied first: Blender keeps counting a removed modifier as a user of the material.
    for socket in mod.node_group.interface.items_tree:
        if socket.in_out == "INPUT" and socket.name == "Material":
            getattr(mod.properties.inputs, socket.identifier).value = None
    obj.modifiers.remove(mod)
    if ink and not ink.users:
        own = ink.node_tree.nodes.get("painted")
        colors = obj.data.attributes.get(own.attribute_name if own else toon_nodes.LINE_ATTR)
        if colors and (own or obj.data.users == 1):
            obj.data.attributes.remove(colors)
        bpy.data.materials.remove(ink)


def _small_picture(image, size=256):
    """The picture as linear colours of this file, shrunk so that one stray pixel does not colour a line."""
    small = image.copy()
    try:
        small.scale(size, size)
        pixels = np.empty(size * size * small.channels, np.float32)
        small.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(small)
    rgb = pixels.reshape(size, size, -1)[..., :3]
    if image.colorspace_settings.name == "sRGB" and not image.is_float:
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        rgb = rgb @ np.linalg.inv(_to_rec709()).T
    return rgb


def _paint_lines(obj):
    """Colours the line like what it goes round, dark rose round pink hair.

    Returns the attribute with the colours, None without a picture. Each object has its own: two on one mesh
    may show different pictures.
    """
    mesh = obj.data
    if obj.type != "MESH" or not mesh.uv_layers.active or not mesh.polygons:
        return None
    cores = [npr_node(m) for m in _materials(obj)]
    nodes = [_image_node(c.inputs["Base Color"]) if c else None for c in cores]
    if not any(nodes):
        return None
    corner, uv = np.empty(len(mesh.loops), int), np.empty(len(mesh.loops) * 2, np.float32)
    mesh.loops.foreach_get("vertex_index", corner)
    mesh.uv_layers.active.uv.foreach_get("vector", uv)
    slot, total = np.empty(len(mesh.polygons), int), np.empty(len(mesh.polygons), int)
    mesh.polygons.foreach_get("material_index", slot)
    mesh.polygons.foreach_get("loop_total", total)
    slot, uv = np.repeat(slot, total), uv.reshape(-1, 2)
    colors = np.zeros((len(corner), 3))
    pictures = {}
    for index, (core, node) in enumerate(zip(cores, nodes, strict=True)):
        mine = slot == index
        if node and node.image.size[0]:
            if node.image not in pictures:
                pictures[node.image] = _small_picture(node.image)
            picture = pictures[node.image]
            size = len(picture)
            at = (np.nan_to_num(uv[mine] % 1.0) * size).astype(int).clip(0, size - 1)
            colors[mine] = picture[at[:, 1], at[:, 0]]
        elif core:
            colors[mine] = tuple(core.inputs["Base Color"].default_value)[:3]
    points = np.zeros((len(mesh.vertices), 4))
    np.add.at(points, corner, np.c_[colors, np.ones(len(corner))])
    rgb = points[:, :3] / np.maximum(points[:, 3:], 1)
    rgb = 0.14 * rgb * rgb / np.maximum(rgb.max(axis=1, keepdims=True), 1e-4)  # darker and stronger in hue
    layer = mesh.attributes.new(toon_nodes.LINE_ATTR, "FLOAT_COLOR", "POINT")  # numbered if the name is taken
    layer.data.foreach_set("color", np.c_[rgb, np.ones(len(rgb))].astype(np.float32).ravel())
    return layer.name


def _scale(obj):
    return max(sum(abs(s) for s in obj.matrix_world.to_scale()) / 3, 1e-6)


def _outline_width(scene, objects, share):
    """A share of the whole character's height in thousandths, so parts done apart get the same line."""
    toons = _all_toon(scene, SHAPES)
    corners = np.array([tuple(o.matrix_world @ Vector(c)) for o in (*objects, *toons) for c in o.bound_box])
    size = corners.max(axis=0) - corners.min(axis=0)
    # Something lying flat has no height to go by.
    return share / 1000 * float(size[2] if size[2] > 1e-3 * size.max() else size.max())


def _add_outline(scene, obj, width, color=None, **style):
    """style: taper, light and distance; `reference` is the camera distance the width is meant for."""
    painted = _paint_lines(obj) if color is None else None
    if color is None:
        core = next(filter(None, map(npr_node, _materials(obj))))
        base = core.inputs["Base Color"]
        tint = (0.35, 0.28, 0.3) if base.is_linked else tuple(base.default_value)[:3]
        color = (*(c * k for c, k in zip(tint, (0.2, 0.14, 0.17), strict=True)), 1.0)
    style = LINE | style
    reference = style.get("reference")
    if reference is None:
        camera = scene.camera
        reference = (camera.matrix_world.translation - obj.matrix_world.translation).length if camera else 0.0
    _node_modifier(
        obj,
        toon_nodes.outline_group(),
        Length=width / _scale(obj),
        Material=_outline_material(color, painted),
        Sun=bpy.data.objects.get(SUN),
        Taper=style["taper"],
        Light=style["light"],
        Distance=style["distance"],
        Reference=reference / _scale(obj),
        **{"Set Back": SET_BACK},
    )


def _outline(ctx, v):
    objects = _npr_objects(ctx, v["objects"])
    color = _hex(v["color"]) if v["color"] else None
    width = _outline_width(ctx.scene, objects, v["width"])
    drawn = [o for o in objects if not _is_drawn(o)]
    for obj in drawn:
        _strip_outline(obj)
        if v["paint"] and toon_nodes.WEIGHT not in obj.vertex_groups:
            group = obj.vertex_groups.new(name=toon_nodes.WEIGHT)
            group.add(range(len(obj.data.vertices)), 1.0, "REPLACE")
        if width > 0:
            _add_outline(ctx.scene, obj, width, color, **{k: v[k] for k in LINE})
    message = f"{len(drawn)} 个物体的描边已更新"
    if len(drawn) < len(objects):
        message += f"；眼睛和眉毛不描边，跳过 {len(objects) - len(drawn)} 个"
    if v["paint"]:
        message += f"；在权重绘制里画顶点组“{toon_nodes.WEIGHT}”，1 为全宽，0 为没有线"
    return Result(True, message, {"objects": [o.name for o in drawn], "width": width})


def _is_drawn(obj):
    """Eyes and brows are drawn already: lines round every layer of an eye only clutter it."""
    return {m[PART] for m in _materials(obj) if npr_node(m)} <= toon.NO_OUTLINE


def _all_toon(scene, types=("MESH",)):
    return [o for o in scene.objects if o.type in types and any(npr_node(m) for m in _materials(o))]


def _draw_lines(ctx, v):
    scene = ctx.scene
    objects = (
        _targets(ctx, v["objects"])
        if v["objects"].strip()
        else [o for o in _all_toon(scene) if not _is_drawn(o)]
    )
    if not objects:
        raise ValueError("场景里没有卡通材质的网格，请先运行 lookdev.toon_apply 或写 objects")
    if scene.camera is None:
        raise ValueError("勾线按相机视角算，场景里要先有相机")
    width = _outline_width(scene, objects, v["width"])
    for obj in objects:
        _strip_outline(obj)
    style = {k: v[k] for k in ("crease", "taper", "wobble", "overshoot", "hidden")}
    line = toon_lines.draw(scene, objects, width, _hex(v["color"]), **style)
    line[toon_lines.OWN] = json.dumps(v | {"objects": ",".join(o.name for o in objects)})
    return Result(
        True, f"{len(objects)} 个物体已勾线，原来的描边壳已去掉", {"line": line.name, "width": width}
    )


def _look_at_sun(sun, azimuth, elevation):
    aim = Vector(
        (np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation), np.sin(elevation))
    )
    sun.matrix_world = Matrix.LocRotScale(aim * 5, aim.to_track_quat("Z", "Y"), None)


def _own_world(world):
    return world is not None and (OWN in world or world.name == WORLD)


def _save_scene(scene):
    if SAVED in scene:
        return
    # toon_quality came first: what was there before it is what counts.
    first = json.loads(scene.get(QUALITY, "{}"))
    scene[SAVED] = {
        "engine": first.get("render.engine", scene.render.engine),
        "view": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure,
        "mirrors": first.get("eevee.use_raytracing", scene.eevee.use_raytracing),
    }
    if scene.world:
        scene["mrelay_npr_world"] = scene.world


def _light(ctx, v):
    scene = ctx.scene
    sun = bpy.data.objects.get(SUN)
    if sun is None or sun.type != "LIGHT":
        sun = bpy.data.objects.new(SUN, bpy.data.lights.new(SUN, "SUN"))
        sun.data.angle = 0.01
    if sun.name not in scene.objects:
        scene.collection.objects.link(sun)
    if v.get("from_light"):
        lamp = scene.objects.get(v["from_light"])
        if lamp is None or lamp.type != "LIGHT":
            raise ValueError(f"当前场景里没有灯 {v['from_light']}")
        turn = lamp.matrix_world.to_quaternion()
        sun.matrix_world = Matrix.LocRotScale(lamp.matrix_world.translation, turn, None)
        sun.data.color = lamp.data.color
    else:
        _look_at_sun(sun, v["azimuth"], v["elevation"])
        sun.data.color = _hex(v["color"])[:3]
    sun.data.energy = np.pi
    sun.data.use_shadow = True
    # A hard edge shows every step of the shadow map: a fine one, and each sample looks a little elsewhere.
    sun.data.shadow_maximum_resolution = 0.0001
    sun.data.use_shadow_jitter = True
    toon_nodes.light_group(sun)
    if v["background"]:
        color = _hex(v["background"])
        _save_scene(scene)
        world = scene.world
        if not _own_world(world) or world.users > 1:  # another scene keeps its background
            world = bpy.data.worlds.new(WORLD)
            world[OWN] = True
        tree = world.node_tree
        tree.nodes.clear()
        back = tree.nodes.new("ShaderNodeBackground")
        back.inputs["Color"].default_value = color
        out = tree.nodes.new("ShaderNodeOutputWorld")
        tree.links.new(back.outputs[0], out.inputs["Surface"])
        scene.world = world
        scene.render.engine = "BLENDER_EEVEE"
        if VIEW not in scene:  # toon_color has chosen another
            scene.view_settings.view_transform = "Standard"
            scene.view_settings.look = "None"
        scene.eevee.use_raytracing = True  # metal shows its surroundings
    return Result(True, f"主光已就位：{sun.name}。转动或改色后画面自动跟随", {"light": sun.name})


def _ensure_light(ctx):
    """Lights the scene unless its key light is there. One taken out by toon_remove comes back as it was."""
    if SUN in ctx.scene.objects and bpy.data.node_groups.get(toon_nodes.LIGHT):
        return
    old = bpy.data.objects.get(SUN)
    kept = (old.matrix_world.copy(), tuple(old.data.color)) if old and old.type == "LIGHT" else None
    _light(ctx, {p.name: p.default for p in LIGHT_PARAMS})
    if kept:
        sun = ctx.scene.objects[SUN]
        sun.matrix_world, sun.data.color = kept


def _part_of(obj, source, asked):
    """The part of a slot, and whether a name told it."""
    if asked != "auto":
        return asked, True
    part = toon.detect_part(obj.name, source.name if source else "")
    return part or "cloth", part is not None


def check_slots(objects):
    """Raises, before anything changes, where a material could not be put on."""
    for obj in objects:
        if not obj.is_editable or not (obj.data.is_editable or obj.data.materials):
            raise ValueError(f"{obj.name} 是从别的文件链接来的，改不了材质；请先做库重写")


def _show(obj, index, mat):
    """Puts a material in a slot of this object alone: on a mesh others use too, the slot leaves the mesh."""
    slot = obj.material_slots[index]
    if slot.link == "DATA" and (obj.data.users > 1 or not obj.data.is_editable):
        slot.link = "OBJECT"
        obj[UNLINKED] = sorted({*obj.get(UNLINKED, ()), index})
    slot.material = mat


def _put_back(obj, index, source):
    """Undoes _show. A slot goes back to the mesh when the mesh still holds the original."""
    slot = obj.material_slots[index]
    left = list(obj.get(UNLINKED, ()))
    slot.material = source
    if index in left:
        left.remove(index)
        if obj.data.materials[index] == source:
            slot.material = None
            slot.link = "DATA"
        if left:
            obj[UNLINKED] = left
        else:
            del obj[UNLINKED]


def _used_by_others(mat, objects):
    """Whether an object outside these shows the material."""
    return any(
        slot.material == mat
        for o in bpy.data.objects
        if o.type in SHAPES and o not in objects
        for slot in o.material_slots
    )


def _toon_slot(obj, index, part, style, made, head, height, all_):
    """Puts the toon material on one slot. Returns the name of a source whose base colour was unreadable."""
    current, unread = obj.material_slots[index].material, None
    # A head centre and the bone it turns with belong to one object, the height of an eye to one slot.
    own = {"eye": (obj, index)}.get(part, obj if part in ("face", "hair", "brow") else None)
    key = (current, part, own)
    if key not in made:
        if npr_node(current):
            made[key] = (
                current.copy() if current in made.values() or _used_by_others(current, all_) else current
            )
        else:
            made[key], known = _convert(current, part)
            unread = None if known else current.name
    mat = made[key]
    source = mat.get(SOURCE)
    source = f"{source.name if source else ''} {obj.name if len(obj.material_slots) == 1 else ''}"
    _preset(mat, part, style)
    _hide_backs(mat, obj, index)
    core = npr_node(mat)
    if part == "hair":
        _bare_color(mat)
    elif part == "eye":
        for name, value in toon.eye_layer(source).items():
            core.inputs[name].default_value = value
    _fit(mat, obj, index, head, height)
    _show(obj, index, mat)
    return unread


def _fit(mat, obj, index, head, height):
    """Sets what depends on the shape the material is on: its size, and where the head or the eye sits."""
    core, part = npr_node(mat), mat[PART]
    core.inputs["Rim Reach"].default_value = height * 0.003
    core.inputs["Contact Distance"].default_value = height * 0.03
    if part == "face":
        core.inputs["Head Center"].default_value = _slot_center(obj, index)
    elif part == "hair":
        core.inputs["Head Center"].default_value = _hair_center(obj, head)
        if not core.inputs["Strand UV"].is_linked:
            core.inputs["Strand UV"].default_value = _strand_uv(obj, index)
    elif part == "eye":
        if core.inputs["Alpha"].is_linked and not core.inputs["Clear"].default_value:
            # A shadow of the lashes painted half clear: dithered, it would leave grain on the white.
            mat.surface_render_method = "BLENDED"
        low, high = _slot_box(obj, index)
        core.inputs["Head Center"].default_value = (low + high) / 2
        core.inputs["Eye Height"].default_value = max(high.z - low.z, 0.0001)


def _keep_rest(obj):
    if RESTED not in obj:
        obj[RESTED] = obj.add_rest_position_attribute
        obj.add_rest_position_attribute = True


def _apply(ctx, v):
    objects = _targets(ctx, v["objects"], SHAPES)
    check_slots(objects)
    color = _hex(v["outline_color"]) if v["outline_color"] else None
    _ensure_light(ctx)
    toon_nodes.core_group()
    height = _outline_width(ctx.scene, objects, 1000.0)
    width = v["outline"] / 1000 * height
    face = _face(ctx.scene, objects)
    head = face.matrix_world @ Vector(_slot_center(face, 0)) if face else None
    made: dict = {}
    report, guessed, unknown, plain = {}, [], [], []
    for obj in objects:
        _strip_outline(obj)
        _keep_rest(obj)
        if not obj.data.materials:
            obj.data.materials.append(None)
        parts = report[obj.name] = []
        for index, current in enumerate(_materials(obj)):
            source = current.get(SOURCE) if npr_node(current) else current
            part, told = _part_of(obj, source, v["part"])
            if not told:
                guessed.append(f"{obj.name}[{index}]")
            unread = _toon_slot(obj, index, part, v["style"], made, head, height, objects)
            if unread:
                unknown.append(unread)
            parts.append(part)
        if width > 0 and not set(parts) <= toon.NO_OUTLINE:
            if obj.type == "MESH":
                _add_outline(ctx.scene, obj, width, color)
            else:
                plain.append(obj.name)
    _set_levels(objects, list(made.values()))
    _follow_head(ctx, objects)
    _set_eye_level(objects)
    message = f"{len(objects)} 个物体已换成卡通材质"
    if guessed:
        message += f"；名字看不出部位、按布料处理：{'、'.join(guessed[:8])}"
    if unknown:
        message += f"；底色取自视图颜色（原材质不是原理化）：{'、'.join(unknown[:8])}"
    if plain:
        message += f"；曲线、文字没有描边，要描边先转成网格：{'、'.join(plain[:8])}"
    return Result(True, message, {"parts": report, "guessed": guessed, "base_color_unknown": unknown})


def _set_eye_level(objects):
    """Tells the faces how high their eyes sit, for the shape the light draws on them."""
    eyes = []
    for obj in objects:
        slots = {k for k, m in enumerate(_materials(obj)) if npr_node(m) and m[PART] == "eye"}
        if obj.type == "MESH" and slots:
            mesh = obj.data
            used = {v for p in mesh.polygons if p.material_index in slots for v in p.vertices}
            eyes += [obj.matrix_world @ Vector(co) for co in face_sdf.vertices(mesh)[sorted(used)].tolist()]
    if not eyes:
        return
    for obj in objects:
        for mat in _materials(obj):
            core = npr_node(mat)
            if core and mat[PART] == "face":
                back, middle = obj.matrix_world.inverted(), Vector(core.inputs["Head Center"].default_value)
                level = np.mean([(back @ p - middle).normalized().z for p in eyes])
                core.inputs["Eye Level"].default_value = max(-0.6, min(0.6, float(level)))


def _node_modifier(obj, group, **values):
    mod = obj.modifiers.get(group.name) or obj.modifiers.new(group.name, "NODES")
    mod.node_group = group
    for name, value in values.items():
        socket = next(s for s in group.interface.items_tree if s.name == name)
        # Looked up anew each time: a kept reference to the inputs can crash Blender.
        getattr(mod.properties.inputs, socket.identifier).value = value
    # Modifiers the user adds later (a rig, a subdivision) must still come before the line.
    mod.use_pin_to_last = group.name == OUTLINE
    return mod


def _npr_objects(ctx, names, types=("MESH",)):
    objects = _targets(ctx, names, types)
    for obj in objects:
        if not any(npr_node(m) for m in _materials(obj)):
            raise ValueError(f"{obj.name} 还没有卡通材质，先运行 lookdev.toon_apply")
    return objects


def _own_materials(objects, wanted):
    """The toon materials of these objects that wanted(core) picks. One others show too is copied first."""
    copies = {}
    for obj in objects:
        for index, mat in enumerate(_materials(obj)):
            core = npr_node(mat)
            if core is None or mat in copies.values() or not wanted(core):
                continue
            if mat not in copies:
                copies[mat] = mat.copy() if _used_by_others(mat, objects) else mat
            _show(obj, index, copies[mat])
    return list(copies.values())


def _set_input(objects, name, value):
    for mat in _own_materials(objects, lambda c: abs(c.inputs[name].default_value - value) >= 1e-6):
        npr_node(mat).inputs[name].default_value = value


def _feed_map(mat, name, image):
    """Feeds one of MAPS from a picture; None takes the picture away."""
    if name in face_sdf.MAPS:
        face_sdf.unhook(mat.node_tree)
    tree, socket = mat.node_tree, npr_node(mat).inputs[name]
    if image is None:
        if socket.is_linked:
            tree.links.remove(socket.links[0])
        return
    node = _image_node(socket)
    if node is None:
        node = tree.nodes.new("ShaderNodeTexImage")
        if name == "Matcap":
            place = tree.nodes.new("ShaderNodeGroup")
            place.node_tree = toon_nodes.matcap_group()
            normal = npr_node(mat).inputs["Normal"]
            tree.links.new(normal.links[0].from_socket, place.inputs["Normal"])
            tree.links.new(place.outputs["Vector"], node.inputs["Vector"])
        elif name == "Face Map Flipped":
            place = tree.nodes.new("ShaderNodeMapping")
            place.inputs["Scale"].default_value[0] = -1.0
            place.inputs["Location"].default_value[0] = 1.0
            tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["UV"], place.inputs["Vector"])
            tree.links.new(place.outputs["Vector"], node.inputs["Vector"])
        tree.links.new(node.outputs["Color"], socket)
    node.image = image


def _table_image(core):
    """The colour table that feeds the shade; None without one."""
    socket = core.inputs["Shade Table"]
    node = socket.links[0].from_node if socket.is_linked else None
    if node is None or node.type != "GROUP":
        return None
    return next((n.image for n in node.node_tree.nodes if n.type == "TEX_IMAGE"), None)


def _strip(image):
    """Size of the squares in a table strip, and whether green runs up. Raises for any other picture."""
    wide, high = image.size
    if high < 2 or wide != high * high:
        raise ValueError(f"{image.name} 不是阴影配色表：要横排的方块，宽是高的平方，比如 1024×32")
    pixels = np.empty(wide * high * image.channels, np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(high, wide, -1)[..., 1]  # rows from the bottom
    return high, bool(pixels[high // 2 :].mean() >= pixels[: high // 2].mean())


def _table_setup(core):
    """How a table of several layers is laid out; None for a plain one."""
    from . import shade_table

    return shade_table.setup_of(core)


def _feed_table(mat, image, setup=None):
    if image is not None and setup:
        from . import shade_table

        shade_table.feed(mat, image, setup)
        return
    tree, core = mat.node_tree, npr_node(mat)
    socket = core.inputs["Shade Table"]
    if socket.is_linked:
        tree.nodes.remove(socket.links[0].from_node)
    if image is None:
        return
    size, upward = _strip(image)
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = toon_nodes.table_group(image, _to_rec709(), size, upward)
    node.location = (core.location.x - 300, core.location.y - 700)
    _carry(tree, core.inputs["Base Color"], node.inputs["Color"])
    tree.links.new(node.outputs["Color"], socket)


def _picture(file):
    path = Path(bpy.path.abspath(file)).expanduser()
    if not path.is_file():
        raise ValueError(f"找不到图片 {path}")
    return bpy.data.images.load(str(path), check_existing=True)


def _ramp(ctx, v):
    """Colour ramps for the edge of the light and for shine, and the colours of the shade."""
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    given = {k: v[k].strip() for k in ("ramp", "shine", "table")}
    pictures = {
        k: _picture(f)
        for k, f in given.items()
        if f and f != "none" and not (k == "ramp" and f in toon.RAMPS)
    }
    if "table" in pictures:
        _strip(pictures["table"])
    if not any(given.values()) and v["keep_hue"] < 0:
        raise ValueError("请选色带、高光色带或阴影配色表，或者写 keep_hue")
    mats = _own_materials(objects, lambda c: True)
    for mat in mats:
        _upgrade(mat.node_tree, npr_node(mat))
        core, tree = npr_node(mat), mat.node_tree
        for key, name, use in (("ramp", "Ramp", "Ramp Use"), ("shine", "Shine Ramp", "Shine Ramp Use")):
            if not given[key]:
                continue
            if given[key] == "none":
                toon_nodes.clear_ramp(tree, core.inputs[name])
            else:
                source = pictures.get(key) or _stops(given[key])
                toon_nodes.feed_ramp(tree, core.inputs[name], source)
            core.inputs[use].default_value = 0.0 if given[key] == "none" else v["strength"]
        if given["ramp"]:
            core.inputs["Ramp Alpha"].default_value = float("ramp" in pictures and v["mask"])
        if given["table"]:
            _feed_table(mat, pictures.get("table"))
            core.inputs["Shade Table Use"].default_value = v["strength"] if "table" in pictures else 0.0
        if v["keep_hue"] >= 0:
            core.inputs["Keep Hue"].default_value = v["keep_hue"]
    return Result(True, f"{len(mats)} 个材质的色带和阴影配色已更新", {"materials": len(mats)})


def _pack_image(path, data):
    """The picture, read as numbers or as colours. One file may serve both ways, as two images."""
    for image in bpy.data.images:
        same = image.filepath and Path(bpy.path.abspath(image.filepath)).resolve() == path.resolve()
        if same and data == (image.colorspace_settings.name == "Non-Color"):
            return image
    image = bpy.data.images.load(str(path), check_existing=False)
    if data:
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"  # the four channels are four masks
    return image


def _pack_map(mat, role, picture, tile, made):
    tree, core = mat.node_tree, npr_node(mat)
    path, channels = picture
    data = role in toon_pack.NORMALS or role in toon_pack.FLOATS
    key = (path, tuple(tile or ()), data)
    if key not in made:
        node = made[key] = tree.nodes.new("ShaderNodeTexImage")
        node.image = _pack_image(path, data)
        node.location = (core.location.x - 900, core.location.y - 300 * len(made))
        if tile:
            place = tree.nodes.new("ShaderNodeMapping")
            place.inputs["Scale"].default_value = (*tile, 1.0)
            place.location = (node.location.x - 220, node.location.y)
            tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["UV"], place.inputs["Vector"])
            tree.links.new(place.outputs["Vector"], node.inputs["Vector"])
    node = made[key]

    def channel(name):
        if name == "a":
            return node.outputs["Alpha"]
        parts = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(node.outputs["Color"], parts.inputs[0])
        return parts.outputs["rgb".index(name)]

    if role in toon_pack.COLORS:
        tree.links.new(node.outputs["Color"], core.inputs[toon_pack.COLORS[role]])
    elif role in toon_pack.NORMALS:
        color = node.outputs["Color"]
        if channels:
            pair = tree.nodes.new("ShaderNodeGroup")
            pair.node_tree = toon_nodes.pair_group()
            for socket, name in zip(pair.inputs, channels, strict=True):
                tree.links.new(channel(name), socket)
            color = pair.outputs[0]
        bump = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(color, bump.inputs["Color"])
        tree.links.new(bump.outputs["Normal"], core.inputs[toon_pack.NORMALS[role]])
    else:
        name, use = toon_pack.FLOATS[role]
        value = channel(channels[-1])
        if (role == "smoothness") != channels.startswith("-"):
            turn = tree.nodes.new("ShaderNodeMath")
            turn.operation = "SUBTRACT"
            turn.inputs[0].default_value = 1.0
            tree.links.new(value, turn.inputs[1])
            value = turn.outputs[0]
        tree.links.new(value, core.inputs[name])
        if use:
            core.inputs[use].default_value = 1.0


def _pack(ctx, v):
    """Dresses toon materials with the pictures and values of a pack."""
    entries = toon_pack.read(Path(bpy.path.abspath(v["folder"])).expanduser())
    for entry in entries:  # everything that can be wrong, before anything changes
        if "table" in entry["maps"]:
            _strip(_pack_image(entry["maps"]["table"][0], False))
    objects = (
        _npr_objects(ctx, v["objects"], SHAPES) if v["objects"].strip() else _all_toon(ctx.scene, SHAPES)
    )
    fits = {}
    for obj in objects:
        for mat in _materials(obj):
            if npr_node(mat) and mat not in fits:
                source = mat.get(SOURCE)
                names = [n for n in (source.name if source else None, mat.name, obj.name) if n]
                fits[mat] = toon_pack.pick(entries, mat[PART], names)
    if not any(fits.values()):
        raise ValueError("材质包里没有一项对得上这些材质，检查 match 和 part")
    left = sorted(m.name for m, entry in fits.items() if entry is None)
    done, faces = 0, set()
    for mat, entry in [(m, e) for m, e in fits.items() if e]:
        mine = _own_materials([o for o in objects if mat in _materials(o)], lambda c, m=mat: c == npr_node(m))
        for own in mine:
            _dress(own, entry)
            _bare_color(own)
            if "face_map" in entry["maps"]:
                faces.add(own)
            done += 1
    _face_side(objects, faces)
    message = f"{done} 个材质已换上材质包"
    if left:
        message += f"；包里没有对应项，没有改：{'、'.join(left[:8])}"
    return Result(True, message, {"materials": done, "left": left})


def _mean(tree, socket, channels):
    node = socket.links[0].from_node
    parts = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(node.outputs["Color"], parts.inputs[0])
    outs = [node.outputs["Alpha"] if c == "a" else parts.outputs["rgb".index(c)] for c in channels]
    mix = tree.nodes.new("ShaderNodeMix")  # half and half; the same channel twice if there is one
    mix.inputs[0].default_value = 0.5
    tree.links.new(outs[0], mix.inputs[2])
    tree.links.new(outs[-1], mix.inputs[3])
    tree.links.new(mix.outputs[0], socket)


def _dress(mat, entry):
    _upgrade(mat.node_tree, npr_node(mat))
    core, tree, made = npr_node(mat), mat.node_tree, {}
    order = sorted(entry["maps"], key=lambda r: (r not in toon_pack.COLORS, r))  # the table reads the base
    for role in order:
        picture = entry["maps"][role]
        if role not in toon_pack.OTHERS:
            _pack_map(mat, role, picture, entry["tile"].get(role), made)
            continue
        image = _pack_image(picture[0], role == "face_map" or role in entry["linear"])
        if role in ("ramp", "shine_ramp"):
            name = "Ramp" if role == "ramp" else "Shine Ramp"
            toon_nodes.feed_ramp(tree, core.inputs[name], image)
            core.inputs[f"{name} Use"].default_value = 1.0
        elif role == "table":
            _feed_table(mat, image)
            core.inputs["Shade Table Use"].default_value = 1.0
        elif role == "matcap":
            _feed_map(mat, "Matcap", image)
            core.inputs["Matcap Strength"].default_value = 1.0
        else:
            for name in MAPS[1:]:
                _feed_map(mat, name, image)
                if picture[1]:  # each channel holds a part of the turn: their mean is the whole
                    _mean(tree, core.inputs[name], picture[1])
            core.inputs["Face Map Use"].default_value = 1.0
    for name, value in entry["values"].items():
        socket = core.inputs[name]
        socket.default_value = toon_nodes.scene_color(toon.linear(value)) if socket.type == "RGBA" else value


def _metal(ctx, v):
    """Metal by colour: gold and cloth painted on one picture."""
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    color = _hex(v["color"])
    mats = _own_materials(objects, lambda c: True)
    for mat in mats:
        _upgrade(mat.node_tree, npr_node(mat))
        core = npr_node(mat)
        core.inputs["Metal Color"].default_value = color
        core.inputs["Metal Range"].default_value = v["range"]
    return Result(True, f"{len(mats)} 个材质里接近 {v['color']} 的地方按金属渲染", {"materials": len(mats)})


def _metal_kind(ctx, v):
    """One of toon.METALS on the metal of these objects; what is no toon material yet becomes one."""
    objects = _targets(ctx, v["objects"], SHAPES)
    bare = [o.name for o in objects if not any(npr_node(m) for m in _materials(o))]
    if bare:
        given = {"objects": ",".join(bare), "part": "metal", "style": "pbr", "outline": 0.0}
        _apply(ctx, _with_defaults("lookdev.toon_apply", **given))
    known = {name: value for name, value in toon.EXTRAS.items() if name.startswith("Metal ")}
    known = {name: value for name, value in known.items() if name not in ("Metal Color", "Metal Range")}
    look = known | {"Metal Shine": 1.0} | toon.METALS[v["kind"]]
    mats = _own_materials(objects, lambda c: True)
    count = 0
    for mat in mats:
        _upgrade(mat.node_tree, npr_node(mat))
        core = npr_node(mat)
        whole = mat.get(PART) == "metal"
        metal = core.inputs["Metal"].is_linked or core.inputs["Metal"].default_value > 0
        if not (whole or metal or core.inputs["Metal Range"].default_value):
            continue  # cloth, skin: no metal here to change
        count += 1
        for name, value in look.items():
            if name == "color":
                socket = core.inputs["Base Color"]
                if whole and not socket.is_linked:
                    socket.default_value = toon_nodes.scene_color(value)
            elif not core.inputs[name].is_linked:
                socket = core.inputs[name]
                socket.default_value = toon_nodes.scene_color(value) if socket.type == "RGBA" else value
        core.inputs["Metal Real"].default_value = v["real"]
    if not count:
        raise ValueError("这些物体上没有金属：先用 toon_metal 点选金属的颜色，或把部位设成 metal")
    return Result(True, f"{count} 个材质的金属换成 {v['kind']}", {"materials": count})


def _world_light(scene):
    """The colours the World gives white surfaces facing the six SIDES, the brightest part of all 1.

    Rendered, so any nodes will do.
    """
    from tempfile import TemporaryDirectory

    shot = bpy.data.scenes.new("world")
    ball = bpy.data.meshes.new("world")
    ball.from_pydata([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], [], [(0, 1, 2, 3)])
    white = bpy.data.materials.new("world")
    white.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 1, 1, 1)
    white.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    ball.materials.append(white)
    eye = bpy.data.cameras.new("world")
    eye.type, eye.ortho_scale = "ORTHO", 1.0
    made = [bpy.data.objects.new("world", ball), bpy.data.objects.new("world", eye)]
    images = []
    try:
        for obj in made:
            shot.collection.objects.link(obj)
        shot.camera, shot.world, shot.render.engine = made[1], scene.world, "BLENDER_EEVEE"
        shot.render.resolution_x = shot.render.resolution_y = 8
        shot.render.image_settings.file_format = "OPEN_EXR"
        colors = []
        with TemporaryDirectory() as folder:
            for k in range(6):
                side = Vector([(k // 2 == axis) * (1 - 2 * (k % 2)) for axis in range(3)])
                turn = Vector((0, -1, 0)).rotation_difference(side).to_matrix().to_4x4()
                made[0].matrix_world = turn
                made[1].matrix_world = (
                    turn @ Matrix.Translation((0, -3, 0)) @ Matrix.Rotation(np.pi / 2, 4, "X")
                )
                shot.render.filepath = str(Path(folder) / f"{k}.exr")
                bpy.ops.render.render(write_still=True, scene=shot.name)
                images.append(bpy.data.images.load(shot.render.filepath))
                pixels = np.array(images[-1].pixels[:]).reshape(-1, images[-1].channels)
                colors.append(pixels[:, :3].mean(axis=0))
    finally:
        bpy.data.scenes.remove(shot)
        for obj in made:
            bpy.data.objects.remove(obj)
        for store, item in ((bpy.data.meshes, ball), (bpy.data.cameras, eye), (bpy.data.materials, white)):
            store.remove(item)
        for image in images:
            bpy.data.images.remove(image)
    most = max(c.max() for c in colors)
    return [(*(c / most), 1.0) if most > 1e-6 else (1.0,) * 4 for c in colors]


def _ambient(ctx, v):
    objects = (
        _npr_objects(ctx, v["objects"], SHAPES) if v["objects"].strip() else _all_toon(ctx.scene, SHAPES)
    )
    if ctx.scene.world is None:
        raise ValueError("场景没有 World，没有环境色可以跟随")
    colors = _world_light(ctx.scene)
    color = tuple(np.mean(colors, axis=0))
    sides = toon_nodes.world_group(ctx.scene.world, colors)
    mats = _own_materials(objects, lambda c: True)
    for mat in mats:
        _upgrade(mat.node_tree, npr_node(mat))
        core = npr_node(mat)
        socket = core.inputs["World Color"]
        socket.default_value = color  # what a file that knows only one colour gets
        node = mat.node_tree.nodes.get(toon_nodes.WORLD_COLOR)
        if node is None:
            node = mat.node_tree.nodes.new("ShaderNodeGroup")
            node.name = node.label = toon_nodes.WORLD_COLOR
            node.location = (core.location.x - 220, core.location.y - 520)
        node.node_tree = sides
        mat.node_tree.links.new(node.outputs[0], socket)
        # Skin that takes on the surroundings looks ill.
        core.inputs["World Tint"].default_value = v["amount"] * (
            0.35 if mat[PART] in ("skin", "face") else 1.0
        )
    # A script that reads a mesh while these wait makes a later render crash, see face_sdf.vertices.
    ctx.view_layer.update()
    return Result(
        True,
        f"{len(mats)} 个材质的暗部跟随环境色",
        {"materials": len(mats), "color": list(color)[:3], "sides": [c[:3] for c in colors]},
    )


def _shadows(ctx, v):
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    length = v["length"] or max(o.dimensions.z for o in objects) * 0.03
    for name, value in (
        ("Self Shadow", v["self_shadow"]),
        ("Near Shadow", v["near"]),
        ("Near Shadow Length", length),
    ):
        _set_input(objects, name, value)
    return Result(
        True, f"{len(objects)} 个物体的投影已调整", {"objects": [o.name for o in objects], "length": length}
    )


_FINE = {
    "eevee": {
        "eevee.taa_render_samples": 128,
        "eevee.shadow_pool_size": "1024",
        "eevee.shadow_step_count": 16,
        "eevee.use_raytracing": True,
        "eevee.ray_tracing_options.resolution_scale": "1",
        "eevee.ray_tracing_options.screen_trace_quality": 1.0,
        "eevee.fast_gi_resolution": "1",
    },
    "cycles": {
        "cycles.samples": 128,
        "cycles.use_denoising": False,  # it would smear the pen lines, and little here is noisy
        "cycles.transparent_max_bounces": 64,  # the hull, the clear layers of an eye, its copy in front
        "cycles.max_bounces": 4,
    },
}


def _reach(scene, path):
    *way, name = path.split(".")
    for part in way:
        scene = getattr(scene, part)
    return scene, name


def _restore_quality(scene):
    saved = scene.get(QUALITY)
    if saved is None:
        return
    for path, value in json.loads(saved).items():
        owner, name = _reach(scene, path)
        setattr(owner, name, value)
    del scene[QUALITY]


def _quality(ctx, v):
    """Sets the scene up for a final picture; what was there before comes back with engine=restore."""
    scene, engine = ctx.scene, v["engine"]
    known = scene.get(QUALITY) is not None
    _restore_quality(scene)
    if engine == "restore":
        return Result(
            True, "渲染设置已恢复" if known else "渲染设置没有改过", {"engine": scene.render.engine}
        )
    if engine == "cycles":
        import addon_utils

        if not addon_utils.check("cycles")[1] and addon_utils.enable("cycles") is None:
            raise ValueError("这个 Blender 没有 Cycles")
    wanted = {"render.engine": "CYCLES" if engine == "cycles" else "BLENDER_EEVEE"} | _FINE[engine]
    if v["samples"]:
        wanted["cycles.samples" if engine == "cycles" else "eevee.taa_render_samples"] = v["samples"]
    before = {}
    for path in wanted:
        owner, name = _reach(scene, path)
        before[path] = getattr(owner, name)
    scene[QUALITY] = json.dumps(before)
    for path, value in wanted.items():
        owner, name = _reach(scene, path)
        setattr(owner, name, value)
    for mat in bpy.data.materials:
        if npr_node(mat):
            _upgrade(mat.node_tree, npr_node(mat))
            _show_core(mat.node_tree, npr_node(mat))
    message = "已设为 EEVEE 高画质"
    others = []
    if engine == "cycles":
        message = "已设为 Cycles 光追，主光的影子由光线算出"
        others = [o.name for o in scene.objects if o.type == "LIGHT" and o.name != SUN and not o.hide_render]
        if others:
            message += f"；Cycles 里卡通材质只算主光，这些灯只留下反光：{'、'.join(others[:8])}"
    return Result(True, message, {"engine": scene.render.engine, "key_light_only": others})


def _with_defaults(name, **given):
    op = REGISTRY.get(name)
    return {p.name: p.default for p in op.params} | given


def _studio(ctx, objects, style):
    """A key light low enough not to drop the bangs over the whole face, a rim from behind, a film curve."""
    defaults = {p.name: p.default for p in LIGHT_PARAMS}
    _light(ctx, defaults | {"azimuth": 0.42, "elevation": 0.38, "background": ""})
    points = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    low, high = (Vector(pick(axis) for axis in zip(*points, strict=True)) for pick in (min, max))
    height = max(high.z - low.z, 0.001)
    done = "主光放在斜前方"
    if not any(o.type == "LIGHT" and o.name != SUN for o in ctx.scene.objects):
        rim = bpy.data.objects.new(RIM, bpy.data.lights.new(RIM, "AREA"))
        rim[RIM] = True  # a second scene's is called RIM.001
        rim.data.shape, rim.data.size = "DISK", height * 0.6
        rim.data.energy = 6 * height * height
        way = Vector((-0.42, 0.9, 0.35)).normalized()
        top = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, high.z - height * 0.12))
        turn = way.to_track_quat("Z", "Y")
        rim.matrix_world = Matrix.LocRotScale(top + way * height * 0.9, turn, None)
        ctx.scene.collection.objects.link(rim)
        done += "，背后补一盏轮廓光"
    if style == "pbr" and ctx.scene.compositing_node_group is None:
        film = {"bloom": 0.12, "exposure": 0.15, "saturation": 1.05, "vignette": 0.0, "tone": 1.0}
        _post(ctx, _with_defaults("lookdev.toon_post", **film))
        done += "，画面加上影调"
    return done


_SKIES = ("TEX_ENVIRONMENT", "TEX_SKY", "TEX_IMAGE", "TEX_COORD", "NEW_GEOMETRY")


def _keep_sky(scene, sky):
    """The key light brings a plain backdrop: a sky or HDRI stays, the shade takes its colours from it."""
    painted = sky and not _own_world(sky) and any(n.type in _SKIES for n in sky.node_tree.nodes)
    if painted and scene.world != sky:
        plain, scene.world = scene.world, sky
        if not plain.users:
            bpy.data.worlds.remove(plain)


def _character(ctx, v):
    """From an imported character to a toon one, in the order that works, and what is left to do by hand."""
    names = v["objects"]
    objects = (
        _targets(ctx, names, SHAPES) if names.strip() else [o for o in ctx.scene.objects if o.type in SHAPES]
    )
    objects = [o for o in objects if not o.hide_render]
    if not objects:
        raise ValueError("场景里没有可处理的模型")
    names = ",".join(o.name for o in objects)
    sky, lit = ctx.scene.world, SUN in ctx.scene.objects
    applied = _apply(
        ctx, _with_defaults("lookdev.toon_apply", objects=names, style=v["style"], outline=v["outline"])
    )
    _keep_sky(ctx.scene, sky)
    done, todo = [applied.message], []
    parts = applied.outputs["parts"]
    if applied.outputs["guessed"]:
        todo.append(
            f"这些物体的部位是猜的，用 toon_apply 的 part 指定：{'、'.join(applied.outputs['guessed'][:8])}"
        )
    faces = [n for n, p in parts.items() if "face" in p]
    eyes = [n for n, p in parts.items() if set(p) & {"eye", "brow"} and "face" not in p]
    hair = [n for n, p in parts.items() if "hair" in p]
    if not faces:
        todo.append("没认出脸：把脸的物体或材质名写上 face 或 脸，再跑一次")
    if faces:
        shadows = _with_defaults("lookdev.toon_shadows", objects=",".join(faces), self_shadow=0.0, near=0.7)
        _shadows(ctx, shadows)
        # The full shadow of the bangs leaves slivers of light on the cheeks. What lies close is enough.
        slots = [m for n in faces for m in _materials(bpy.data.objects[n]) if npr_node(m)]
        for mat in slots:
            if mat.get(PART) == "face":
                npr_node(mat).inputs["Cast Shadow"].default_value = 0.0
        done.append("脸上只留刘海、眼皮贴近处的窄影，深浅是 Near Shadow；整片头发影调 Cast Shadow")
        try:
            # A face that has a map keeps it, whichever else has none.
            bare = [
                obj.name
                for pieces in face_sdf.faces(_slots_of([ctx.scene.objects[n] for n in faces], "face"))
                if not any(_has_face_map(o) for o in pieces)
                for obj in pieces
            ]
            if bare:
                baked = _face_sdf(ctx, _with_defaults("lookdev.toon_face_sdf", objects=",".join(bare)))
                done.append(baked.message)
        except ValueError as error:
            todo.append(f"脸部阴影图没烘焙：{error}")
    solid = {o.name for o in objects if o.type == "MESH"}
    drawn = [n for n in eyes if n not in solid]
    if drawn:
        todo.append(f"不是网格，透不过刘海，先转成网格再跑 toon_through：{'、'.join(drawn[:8])}")
    seen = [n for n in eyes if n in solid]
    face = max(
        (n for n in faces if n in solid), key=lambda n: bpy.data.objects[n].dimensions.length, default=None
    )
    # Lashes painted with the face's picture count as face. Without them the bare edge of the iris would show.
    seen += [
        n for n in faces if n in solid and n != face and _on_face(*(bpy.data.objects[k] for k in (n, face)))
    ]
    if seen and hair and face:
        # Named here: the face may be known by its material alone.
        through = _with_defaults("lookdev.toon_through", objects=",".join(seen), face=face)
        done.append(_through(ctx, through).message)
    elif hair and not drawn:
        todo.append("眼睛和脸是同一个物体或没认出来，透不过刘海：把眼睛、睫毛、眉毛拆成单独的物体")
    if v["studio"] and not lit:  # a key light that is there already was placed by someone
        done.append(_studio(ctx, objects, v["style"]))
    if ctx.scene.world:
        done.append(_ambient(ctx, _with_defaults("lookdev.toon_ambient", objects=names)).message)
    bare = [o.name for o in objects if o.type == "MESH" and not o.data.uv_layers]
    if bare:
        todo.append(f"没有 UV，贴图和发丝方向用不上：{'、'.join(bare[:8])}")
    message = "；".join(done)
    if todo:
        message += "。还要处理：" + "；".join(todo)
    return Result(True, message, {"parts": parts, "done": done, "todo": todo})


def _lamps(ctx, names):
    lamps = []
    for name in filter(None, (n.strip() for n in names.split(","))):
        lamp = ctx.scene.objects.get(name)
        if lamp is None or lamp.type != "LIGHT":
            raise ValueError(f"场景里没有叫 {name} 的灯")
        lamps.append(lamp)
    if not lamps:
        raise ValueError("请在 lamps 里写灯的物体名")
    return lamps


def _light_group(ctx, v):
    """Keeps lamps for some objects. Every material has one group; a lamp lists its groups as bits."""
    lamps = _lamps(ctx, v["lamps"])
    if v["objects"].strip().lower() == "all":
        for lamp in lamps:
            lamp.pop(toon_nodes.LAMP_GROUPS, None)
        return Result(True, f"{len(lamps)} 盏灯照所有物体", {"lamps": [o.name for o in lamps], "groups": []})
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    toon = {m for m in bpy.data.materials if npr_node(m)}
    for mat in toon:
        _upgrade(mat.node_tree, npr_node(mat))
    chosen = set(_own_materials(objects, lambda c: True))

    def group(mat):
        return round(npr_node(mat).inputs["Light Group"].default_value)

    rest = {m for m in bpy.data.materials if npr_node(m)} - chosen
    taken = {group(m) for m in rest | chosen}
    moves = {}
    for number in sorted({group(m) for m in chosen}):
        if number and number not in {group(m) for m in rest}:
            moves[number] = number  # the group is chosen as a whole: it stays as it is
            continue
        free = next((n for n in range(1, 21) if n not in taken), None)
        if free is None:
            raise ValueError("灯光分组最多 20 组，先用 objects=all 放开一些灯")
        taken.add(free)
        moves[number] = free
    for lamp in bpy.data.objects:  # lamps already kept for a group follow the part of it that moves
        bits = int(lamp.get(toon_nodes.LAMP_GROUPS, 0))
        for old, new in moves.items():
            if old and bits >> (old - 1) & 1:
                bits |= 1 << (new - 1)
        if bits:
            lamp[toon_nodes.LAMP_GROUPS] = bits
    for mat in chosen:
        npr_node(mat).inputs["Light Group"].default_value = moves[group(mat)]
    bits = sum(1 << (n - 1) for n in set(moves.values()))
    for lamp in lamps:
        lamp[toon_nodes.LAMP_GROUPS] = bits
        lamp.update_tag()
    return Result(
        True,
        f"{len(lamps)} 盏灯只照这 {len(objects)} 个物体",
        {"lamps": [o.name for o in lamps], "groups": sorted(set(moves.values()))},
    )


def _maps(ctx, v):
    wanted = [(k, v[k].strip()) for k in ("face_map", "matcap") if v[k].strip()]
    if not wanted:
        raise ValueError("请选一张脸部阴影图或反射图；写 none 为去掉")
    pictures = {}
    for kind, file in wanted:
        path = Path(bpy.path.abspath(file)).expanduser()
        if file != "none" and not path.is_file():
            raise ValueError(f"找不到图片 {path}")
        pictures[kind] = None if file == "none" else path
    objects = _npr_objects(ctx, v["objects"], SHAPES)
    if "face_map" in pictures:
        faces = [o for o in objects if any(npr_node(m) and m[PART] == "face" for m in _materials(o))]
        if not faces:
            raise ValueError("选中的物体没有脸部材质，先用 lookdev.toon_apply 把部位设成 face")
        if any(o.type == "MESH" and not o.data.uv_layers for o in faces):
            raise ValueError("脸没有 UV，贴不上阴影图")
    count, changed = 0, set()
    for kind, path in pictures.items():
        image = bpy.data.images.load(str(path), check_existing=True) if path else None
        names, use = (("Matcap",), "Matcap Strength") if kind == "matcap" else (MAPS[1:], "Face Map Use")
        if image and kind == "face_map":
            image.colorspace_settings.name = "Non-Color"
        for mat in _own_materials(objects, lambda c: True):
            if kind == "face_map" and mat[PART] != "face":
                continue
            _upgrade(mat.node_tree, npr_node(mat))
            for name in names:
                _feed_map(mat, name, image)
            npr_node(mat).inputs[use].default_value = v["strength"] if image else 0.0
            if kind == "face_map":
                changed.add(mat)
            count += 1
    if "face_map" in pictures:
        for obj in objects:
            _drop_face_layer(obj)
    _face_side(objects, changed)
    return Result(True, f"{count} 个材质的贴图已更新", {"materials": count})


def _drop_face_layer(obj):
    """The UV layer of a baked face map goes once no object with this mesh shows such a map."""
    shown = (m for o in bpy.data.objects if o.data == obj.data for m in _materials(o) if npr_node(m))
    if not any(face_sdf.is_hooked(m.node_tree) for m in shown):
        face_sdf.drop_layer(obj)


def _slots_of(objects, part):
    """(object, slots) for every mesh that shows this part."""
    found = [
        (o, {k for k, m in enumerate(_materials(o)) if npr_node(m) and m[PART] == part})
        for o in objects
        if o.type == "MESH"
    ]
    return [(o, slots) for o, slots in found if slots]


def _has_face_map(obj):
    cores = [npr_node(m) for m in _materials(obj) if npr_node(m) and m[PART] == "face"]
    return any(c.inputs["Face Map"].is_linked for c in cores)


def _face_sdf(ctx, v):
    """Bakes a shadow map for the faces among the objects, or takes it away again."""
    objects = _npr_objects(ctx, v["objects"])
    faces = _slots_of(objects, "face")
    if not faces:
        raise ValueError("选中的物体没有脸部材质，先用 lookdev.toon_apply 把部位设成 face")

    shown = {npr_node(_materials(o)[k]) for o, slots in faces for k in slots}
    mats = _own_materials([o for o, _ in faces], lambda core: core in shown)
    if v["remove"]:
        for mat in mats:
            if face_sdf.is_hooked(mat.node_tree):
                face_sdf.unhook(mat.node_tree)
                npr_node(mat).inputs["Face Map Use"].default_value = 0.0
        for obj, _ in faces:
            _drop_face_layer(obj)
        return Result(True, f"{len(faces)} 个物体的脸部阴影图已去掉", {"faces": []})
    root = prefs.project_root()
    folder = inside(root / "lookdev", root)
    v = v | {"resolution": int(v["resolution"]), "supersample": int(v["supersample"])}
    done = []
    for image, layers, found in face_sdf.bake(faces, _slots_of(ctx.scene.objects, "eye"), v, folder):
        for name, layer in layers.items():
            obj = ctx.scene.objects[name]
            for mat in _materials(obj):
                if mat in mats:
                    _upgrade(mat.node_tree, npr_node(mat))
                    face_sdf.hook(mat.node_tree, npr_node(mat), image, layer)
        done.append({"objects": list(layers), "file": bpy.path.abspath(image.filepath), "found": found})
    message = f"{len(done)} 张脸的阴影图已烘焙并接上"
    if any(d["found"]["eye_src"] == "eye_fallback" for d in done):
        message += "；没找到眼睛，眼下三角光按比例放的，看图后用 triangle_move 挪"
    return Result(True, message, {"faces": done})


VIEWS = {"standard": "Standard", "aces1": "ACES 1.3", "aces2": "ACES 2.0"}
SPACES = {"rec709": "Linear Rec.709", "acescg": "ACEScg"}
SPACE_IDS = {"Linear Rec.709": "lin_rec709", "ACEScg": "acescg", "Linear Rec.2020": "lin_rec2020"}


def _color(ctx, v):
    scene = ctx.scene
    space = SPACES.get(v["working"])
    if space and bpy.data.colorspace.working_space != space:
        bpy.ops.wm.set_working_color_space(working_space=space, convert_colors=True)
    if v["view"] != "keep":
        _save_scene(scene)
        scene.view_settings.view_transform = VIEWS[v["view"]]
        scene.view_settings.look = "None"
        scene.view_settings.exposure = v["exposure"] if v["view"] != "standard" else 0.0
        scene[VIEW] = True
    if v["output"] == "aces":
        image = scene.render.image_settings
        image.media_type = "IMAGE"
        image.file_format = "OPEN_EXR"
        image.color_mode = "RGBA"
        image.color_depth = "16"
        image.color_management = "OVERRIDE"
        image.linear_colorspace_settings.name = "ACES2065-1"
    space, view = bpy.data.colorspace.working_space, scene.view_settings.view_transform
    return Result(True, f"工作空间 {space}，画面显示 {view}", {"working": space, "view": view})


def _to_rec709():
    """Rows of the matrix from the scene's colour space to linear Rec.709."""
    axes = [Color(c).from_scene_linear_to_rec709_linear() for c in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    return [[axis[row] for axis in axes] for row in range(3)]


def _view_table(scene, folder):
    """What the scene's view transform makes of colours evenly spread in ACEScct; red runs fastest."""
    n = toon_code.SIZE
    at = np.arange(n) / (n - 1)
    ap1 = np.where(at > 0.155251141552511, 2.0 ** (at * 17.52 - 9.72), (at - 0.0729055) / 10.5402377)
    blue, green, red = np.meshgrid(ap1, ap1, ap1, indexing="ij")
    colors = np.stack([red, green, blue], axis=-1).reshape(-1, 3)
    back = np.linalg.inv(np.array(toon_code.AP1) @ np.array(_to_rec709()))
    pixels = np.ones((n**3, 4), np.float32)
    pixels[:, :3] = colors @ back.T
    table = bpy.data.images.new("view", n * n, n, float_buffer=True)
    shot = bpy.data.scenes.new("view")
    file = folder / "view.png"
    read = None
    try:
        table.colorspace_settings.name = bpy.data.colorspace.working_space
        table.pixels.foreach_set(pixels.ravel())
        shot.display_settings.display_device = scene.display_settings.display_device
        for name in ("view_transform", "look", "exposure", "gamma"):
            setattr(shot.view_settings, name, getattr(scene.view_settings, name))
        settings = shot.render.image_settings
        settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGB", "16"
        table.save_render(str(file), scene=shot)
        read = bpy.data.images.load(str(file), check_existing=False)
        read.colorspace_settings.name = "Non-Color"
        out = np.empty(len(read.pixels), np.float32)
        read.pixels.foreach_get(out)
        return out.reshape(n**3, -1)[:, :3]
    finally:
        file.unlink(missing_ok=True)
        for image in filter(None, (table, read)):
            bpy.data.images.remove(image)
        bpy.data.scenes.remove(shot)


def _veil(ctx, name):
    """The hair whose picture says by its alpha where eyes show, with the picture and the UV map; or None."""
    found = []
    for obj in _targets(ctx, name) if name else _all_toon(ctx.scene):
        for index, mat in enumerate(_materials(obj)):
            node = _image_node(npr_node(mat).inputs["Base Color"]) if npr_node(mat) else None
            if node is None or not (name or mat[PART] == "hair") or not obj.data.uv_layers:
                continue
            image = node.image
            if image.channels != 4 or not len(image.pixels):
                continue
            count = _clear_area(obj, index, _alphas(image))
            if count:
                found.append((count, obj, image, _shown_uv(obj.data).name))
    if name and not found:
        raise ValueError(f"{name} 的底色贴图没有透明的地方，定不出哪里透出眼睛")
    return max(found, key=lambda f: f[0])[1:] if found else None


def _through(ctx, v):
    objects = _npr_objects(ctx, v["objects"])
    face = _targets(ctx, v["face"])[0] if v["face"] else _face(ctx.scene)
    if face in objects:
        raise ValueError("脸和眼睛是同一个物体，先把眼睛和眉毛拆成单独的物体")
    distance = v["distance"] or (face.dimensions.x * 0.5 if face else 0.0)
    if not distance:
        raise ValueError("没找到脸，估不出距离：请写 face 或 distance")
    hair = v["hair"].strip()
    veil = None if hair == "none" else _veil(ctx, hair)
    group = toon_nodes.through_group()
    for obj in objects:
        mask = dict(zip(("Hair", "Mask", "Mask UV"), veil or (None, None, ""), strict=True))
        _node_modifier(obj, group, Length=distance / _scale(obj), Face=face, **mask)
    _set_input(objects, "Through Alpha", v["alpha"] or 0.45)
    message = f"{len(objects)} 个物体会透过刘海显示"
    if veil:
        message += f"，哪里透按 {veil[0].name} 贴图的透明通道"
    if face is None:
        message += "；没找到脸，眼皮后面的部分也会露出来，请在 face 里写脸的物体名"
    return Result(
        True,
        message,
        {
            "objects": [o.name for o in objects],
            "face": face.name if face else None,
            "distance": distance,
            "hair": veil[0].name if veil else None,
        },
    )


def _fur(ctx, v):
    objects = _npr_objects(ctx, v["objects"])
    group = toon_nodes.fur_group()
    for obj in objects:
        _node_modifier(obj, group, Length=v["length"] / _scale(obj))
    _set_input(objects, "Fur Density", v["density"])
    return Result(True, f"{len(objects)} 个物体加了 8 层毛发壳", {"objects": [o.name for o in objects]})


def _is_post(group):
    return group is not None and "mrelay_values" in group


def _drop_post(scene):
    """Back to the compositor the scene had before toon_post. One of the user's own is left alone."""
    group = scene.compositing_node_group
    if _is_post(group):
        scene.compositing_node_group = scene.get("mrelay_npr_compositor")
        scene.render.use_compositing = scene.get(COMPOSITED, scene.render.use_compositing)
        if not group.users:
            bpy.data.node_groups.remove(group)
    for key in ("mrelay_npr_compositor", COMPOSITED):
        if key in scene:
            del scene[key]


def _post(ctx, v):
    scene = ctx.scene
    current = scene.compositing_node_group
    if not _is_post(current):
        scene[COMPOSITED] = scene.render.use_compositing
        if current is not None:
            current.use_fake_user = True
            scene["mrelay_npr_compositor"] = current
    scene.compositing_node_group = toon_nodes.post_group(
        v["bloom"], v["exposure"], v["saturation"], v["vignette"], v.get("tone", 0.0), v.get("film")
    )
    scene.compositing_node_group["mrelay_values"] = json.dumps(v)  # read back by the export
    if _is_post(current) and not current.users:
        bpy.data.node_groups.remove(current)
    scene.render.use_compositing = True
    return Result(True, "整帧后处理已接上：泛光、曝光、影调、饱和度、暗角")


def _plain_post(values):
    """What another scene can use. The film look is measured for one camera: run toon_film there again."""
    return {name: value for name, value in values.items() if name != "film"}


def _modifier_values(obj, name):
    """The inputs of one of our node modifiers; None when the object has none."""
    mod = obj.modifiers.get(name)
    if mod is None or mod.node_group is None:
        return None
    sockets = [s for s in mod.node_group.interface.items_tree if s.in_out == "INPUT" and s.name != "Geometry"]
    return {s.name: getattr(mod.properties.inputs, s.identifier).value for s in sockets}


def _is_painted(socket):
    """Fed by something other than the plain geometry normal."""
    return socket.is_linked and socket.links[0].from_node.type != "NEW_GEOMETRY"


def _image_node(socket):
    """The image node that alone feeds a colour or normal input."""
    if not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type == "NORMAL_MAP" and node.space == "TANGENT" and node.inputs["Color"].is_linked:
        node = node.inputs["Color"].links[0].from_node
    return node if node.type == "TEX_IMAGE" and node.image else None


def _is_mask(node, output):
    """Whether the file read as plain numbers gives what this output feeds a single value with."""
    image = node.image
    if output != "Color" or image.colorspace_settings.name != "Non-Color":
        return False
    if image.channels < 3 or not len(image.pixels):
        return True
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, image.channels)
    return bool(np.abs(pixels[:, :3] - pixels[:, :1]).max() < 1e-3)


def _save_mask(node, output, folder, done):
    """Writes what a single value reads from the picture: its alpha, or how bright its colour is."""
    image = node.image
    if _is_mask(node, output):
        return _save_image(image, folder, done)
    if (image.name, output) in done:
        return done[image.name, output]
    space = image.colorspace_settings.name
    if not image.pixels or (output == "Color" and space not in ("sRGB", "Non-Color", "Linear Rec.709")):
        return None
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, image.channels)
    if output == "Alpha":
        grey = pixels[:, 3] if image.channels == 4 else np.ones(len(pixels), np.float32)
    else:
        rgb, luma = pixels[:, :3] if image.channels > 2 else pixels[:, :1].repeat(3, 1), LUMA
        if space == "sRGB" and not image.is_float:
            rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        elif space == "Non-Color":  # taken for colours of the scene
            luma = LUMA @ _to_rec709()
        grey = rgb @ luma
    name = f"{len(done):02d}_{toon_mtlx.ident(Path(image.name).stem)}_{output.lower()}.exr"
    (folder / "textures").mkdir(exist_ok=True)
    copy = bpy.data.images.new(name, *image.size, float_buffer=True, is_data=True)
    copy.pixels.foreach_set(np.c_[grey, grey, grey, np.ones(len(grey))].astype(np.float32).ravel())
    copy.file_format = "OPEN_EXR"
    copy.save(filepath=str(folder / "textures" / name))
    bpy.data.images.remove(copy)
    done[image.name, output] = f"textures/{name}"
    return done[image.name, output]


def _save_image(image, folder, done):
    if image.name in done:
        return done[image.name]
    path = Path(bpy.path.abspath(image.filepath_raw, library=image.library))
    disk = image.source == "FILE" and not image.packed_file and not image.is_dirty and path.is_file()
    suffix = path.suffix.lower() if disk else ".exr" if image.is_float else ".png"
    name = f"{len(done):02d}_{toon_mtlx.ident(Path(image.name).stem)}{suffix}"
    (folder / "textures").mkdir(exist_ok=True)
    if disk:
        shutil.copyfile(path, folder / "textures" / name)
    else:
        copy = image.copy()
        copy.file_format = "OPEN_EXR" if image.is_float else "PNG"
        copy.save(filepath=str(folder / "textures" / name), save_copy=True)
        bpy.data.images.remove(copy)
    done[image.name] = f"textures/{name}"
    return done[image.name]


def _export_material(mat, name, folder, images, lost):
    core = npr_node(mat)
    _upgrade(mat.node_tree, core)
    values, textures, procedural = {}, {}, []

    def saved(node, socket):
        if socket.type != "VALUE":
            return _save_image(node.image, folder, images)
        return _save_mask(node, socket.links[0].from_socket.name, folder, images)

    for socket in (*toon_mtlx.COLORS, *toon_mtlx.FLOATS, "Head Center"):
        value = core.inputs[socket].default_value
        values[socket] = value if isinstance(value, float) else tuple(value)[:3]
    for socket in PAINTED:
        if not _is_painted(core.inputs[socket]):
            continue
        node = _image_node(core.inputs[socket]) if socket not in ("Emission", "Alpha") else None
        file = node and saved(node, core.inputs[socket])
        if not file:
            procedural.append(socket)
            lost.append(f"{mat.name}：{socket}")
            continue
        textures[socket] = file
        if node.inputs["Vector"].is_linked and node.inputs["Vector"].links[0].from_node.type == "MAPPING":
            lost.append(f"{mat.name}：{socket} 贴图的缩放和位移")
    for socket in MAPS:
        if core.inputs[socket].is_linked:
            node = _image_node(core.inputs[socket])
            file = node and saved(node, core.inputs[socket])
            if file:
                textures[socket] = file
            else:
                lost.append(f"{mat.name}：{socket}")
                if socket in face_sdf.MAPS:  # half a map would shade the face flat
                    values["Face Map Use"] = 0.0
    for socket in ("Shine Normal", *toon.EXTRAS):  # masks only this Blender file has
        if core.inputs[socket].is_linked:
            lost.append(f"{mat.name}：{socket}")
    pbr = {}
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf:
        for target, socket in (("base_metalness", "Metallic"), ("specular_roughness", "Roughness")):
            pbr[target] = bsdf.inputs[socket].default_value
    extra = {n: core.inputs[n].default_value for n in toon.EXTRAS}
    extra |= {n: tuple(core.inputs[n].default_value)[:3] for n in toon.EXTRA_COLORS}
    ramps = {}
    for socket in toon.RAMP_SOCKETS:
        source = toon_nodes.ramp_source(core.inputs[socket])
        if isinstance(source, bpy.types.Image):
            ramps[socket] = {
                "file": _save_image(source, folder, images),
                "linear": source.colorspace_settings.name == "Non-Color",
            }
        elif source:
            ramps[socket] = source
        elif core.inputs[socket].is_linked:
            lost.append(f"{mat.name}：{socket}")
    if table := _table_image(core):
        ramps["Shade Table"] = _save_image(table, folder, images)
        if setup := _table_setup(core):
            ramps["Shade Table"] = {"file": ramps["Shade Table"], "setup": setup}
    return {
        "name": name,
        "values": values,
        "textures": textures,
        "pbr": pbr,
        "procedural": procedural,
        "extra": extra,
        "ramps": ramps,
    }


def _export(ctx, v):
    scene = ctx.scene
    names = v["objects"].strip()
    objects = _npr_objects(ctx, names, SHAPES) if names else _all_toon(scene, SHAPES)
    if not objects:
        raise ValueError("场景里没有卡通材质，先运行 lookdev.toon_apply")
    root = prefs.project_root()
    folder = inside(root / "lookdev" / f"toon-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}", root)
    folder.mkdir(parents=True)
    idents, procedural, materials, images, lost, assign, listed, split = {}, {}, [], {}, [], [], {}, []
    for obj in objects:
        slots = []
        for index, mat in enumerate(_materials(obj)):
            if npr_node(mat) is None:
                continue
            if mat not in idents:
                idents[mat] = f"{toon_mtlx.ident(mat.name)}_{len(idents)}"
                materials.append(_export_material(mat, idents[mat], folder, images, lost))
                procedural[idents[mat]] = materials[-1]["procedural"]
            shown = _image_node(npr_node(mat).inputs["Base Color"])
            slots.append(
                {
                    "index": index,
                    "material": idents[mat],
                    "part": mat[PART],
                    "style": mat.get(STYLE, "cel"),
                    "bare": bool(shown and BARE in shown.image),
                }
            )
            geom = f"/{toon_mtlx.ident(obj.name)}"
            assign.append((f"{geom}/{idents[mat]}" if len(obj.material_slots) > 1 else geom, idents[mat]))
        if len(obj.material_slots) > 1:
            split.append(obj.name)
        entry = {"slots": slots}
        hull = _modifier_values(obj, OUTLINE)
        if hull:
            entry["outline"] = {
                "width": hull["Length"] * _scale(obj),
                "color": list(hull["Material"].node_tree.nodes["color"].inputs["Color"].default_value),
                "local": hull["Material"].node_tree.nodes["color"].inputs["Color"].is_linked,
                "taper": hull["Taper"],
                "light": hull["Light"],
                "distance": hull["Distance"],
                "reference": hull["Reference"] * _scale(obj),
                "weights": toon_nodes.WEIGHT if toon_nodes.WEIGHT in obj.vertex_groups else None,
            }
        core = next(filter(None, map(npr_node, _materials(obj))))
        through, fur = _modifier_values(obj, toon_nodes.THROUGH), _modifier_values(obj, toon_nodes.FUR)
        if through:
            face = through["Face"]
            entry["through"] = {
                "distance": through["Length"] * _scale(obj),
                "alpha": core.inputs["Through Alpha"].default_value,
                "face": face.name if face else "",
                "hair": through["Hair"].name if through.get("Hair") else "",
            }
        if fur:
            entry["fur"] = {
                "length": fur["Length"] * _scale(obj),
                "density": core.inputs["Fur Density"].default_value,
            }
        listed[obj.name] = entry
    sun = bpy.data.objects.get(SUN)
    aim = tuple(sun.matrix_world.to_quaternion() @ Vector((0, 0, 1)))
    light = {"light_direction": aim, "light_color": tuple(sun.data.color)}
    world = scene.world if _own_world(scene.world) else None
    back = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None) if world else None
    post = scene.compositing_node_group
    line = toon_lines.find(scene)
    space = SPACE_IDS[bpy.data.colorspace.working_space]
    to_rec709 = _to_rec709()
    tone = np.linalg.inv(to_rec709).tolist()
    settings = {
        "format": "mrelay-toon",
        "version": 1,
        "space": {"up": "Z", "front": "-Y", "handedness": "right", "unit": "m", "color": space},
        "materials": "look.mtlx",
        "light": light,
        "background": list(back.inputs["Color"].default_value) if back else None,
        "view": scene.view_settings.view_transform,
        "post": _plain_post(json.loads(post["mrelay_values"])) if _is_post(post) else None,
        "lines": json.loads(line[toon_lines.OWN]) if line else None,
        "extra": {m["name"]: m["extra"] for m in materials},
        "ramps": {m["name"]: m["ramps"] for m in materials if m["ramps"]},
        "procedural": {k: sockets for k, sockets in procedural.items() if sockets},
        "objects": listed,
    }
    inside(folder / "look.mtlx", root).write_text(
        toon_mtlx.build(materials, light, assign, space, tone), encoding="utf-8"
    )
    inside(folder / "look.json", root).write_text(
        json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    table = _view_table(scene, folder)
    glsl = toon_code.source("glsl", space, to_rec709, tone)
    look = scene.view_settings
    plain = (
        (look.view_transform, look.look) == ("Standard", "None")
        and (look.exposure, look.gamma) == (0.0, 1.0)
        and scene.display_settings.display_device == "sRGB"
    )
    data = (np.clip(table, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()
    for name, text in (
        ("toon.glsl", glsl),
        ("toon.ush", toon_code.source("hlsl", space, to_rec709, tone)),
        ("view.cube", toon_code.cube(table, settings["view"])),
        ("preview.html", toon_code.page(materials, light, settings["background"], glsl, data, plain)),
    ):
        inside(folder / name, root).write_text(text, encoding="utf-8")
    message = f"已导出 {len(materials)} 个材质到 {folder}"
    shown = [
        n
        for n in (
            "Ramp Use",
            "Shade Table Use",
            "Keep Hue",
            "Strand Lines",
            "Strand Detail",
            "Eye Shade",
            "Eye Glow",
            "Clear",
            "Iridescence",
            "Scatter",
            "World Tint",
            "Metal Range",
            "Metal Shine",
            "Metal Real",
            "Near Shadow",
            "Light Group",
        )
        if any(m["extra"][n] > 0 for m in materials)
    ]
    if shown:
        message += f"；这些效果只在 Blender 里有，MaterialX 里没有：{'、'.join(shown)}"
    if split:
        message += (
            "；这些物体用了多个材质，MaterialX 里按“/物体/材质”分面，"
            f"别的软件要有同名的面组才对得上：{'、'.join(split[:8])}"
        )
    if lost:
        message += (
            "；这些输入没有带出，只写了默认值（底色、法线、金属度、粗糙度烘焙成贴图后可以带出，"
            f"自发光和透明不行）：{'、'.join(lost[:8])}"
        )
    return Result(
        True,
        message,
        {"folder": str(folder), "materials": len(materials), "not_exported": lost, "split": split},
    )


def _load_textures(mat, textures, procedural, folder):
    """Makes the inputs what the file says; links the material brought along do not outrank it."""
    tree, core = mat.node_tree, npr_node(mat)
    for name in PAINTED:
        socket = core.inputs[name]
        if name not in textures:
            if name not in procedural and _is_painted(socket):
                tree.links.remove(socket.links[0])
                if name == "Normal":
                    tree.links.new(tree.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], socket)
            continue
        image = _pack_image(inside(folder / textures[name], folder), name != "Base Color")
        old = _image_node(socket)
        used = [link for out in old.outputs for link in out.links] if old else []
        if len(used) == 1 and used[0].from_socket.name == "Color":  # keeps the UV map and mapping it has
            old.image = image
            continue
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        if old and old.inputs["Vector"].is_linked:  # another input reads the old one as well
            tree.links.new(old.inputs["Vector"].links[0].from_socket, node.inputs["Vector"])
        out = node.outputs["Color"]
        if name == "Normal":
            bump = tree.nodes.new("ShaderNodeNormalMap")
            tree.links.new(out, bump.inputs["Color"])
            out = bump.outputs["Normal"]
        tree.links.new(out, socket)


def _load_maps(mat, textures, folder):
    for name in MAPS:
        image = None
        if name in textures:
            image = _pack_image(inside(folder / textures[name], folder), name != "Matcap")
        _feed_map(mat, name, image)


def _numbers(holder, name, count=1):
    value = holder[name]
    values = value if count > 1 else [value]
    if len(values) != count or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in values):
        raise TypeError(name)


def _check_scene(settings):
    _numbers(settings["light"], "light_direction", 3)
    _numbers(settings["light"], "light_color", 3)
    if settings["background"] is not None:
        _numbers(settings, "background", 4)
    if settings["post"] is not None:
        for name in ("bloom", "exposure", "saturation", "vignette"):
            _numbers(settings["post"], name)
        if "tone" in settings["post"]:  # files from before had none
            _numbers(settings["post"], "tone")
    lines = settings.get("lines")
    if lines:
        for name in ("width", "crease", "taper", "wobble", "overshoot", "hidden"):
            _numbers(lines, name)
        _hex(lines["color"])
        lines["objects"].split(",")


def _check_extras(entry):
    for part, names in (
        ("outline", ("width", *LINE, "reference")),
        ("through", ("distance", "alpha")),
        ("fur", ("length", "density")),
    ):
        if entry.get(part):
            for name in names:
                _numbers(entry[part], name)
    if entry.get("outline"):
        _numbers(entry["outline"], "color", 4)
    if entry.get("through") and not isinstance(entry["through"]["face"], str):
        raise TypeError("face")


def _check_surfaces(surfaces, folder):
    for surface in surfaces.values():
        for name in surface["values"]:
            _numbers(surface["values"], name, 1 if name in toon_mtlx.FLOATS else 3)
        for file in surface["textures"].values():
            if not inside(folder / file, folder).is_file():
                raise ValueError(f"缺少贴图 {file}")


def _match_space(settings, surfaces, todo):
    """Turns the file's colours into those of this scene: the two may work in different spaces."""
    made, here = settings["space"]["color"], SPACE_IDS[bpy.data.colorspace.working_space]
    if made == here:
        return
    names = {v: k for k, v in SPACE_IDS.items()}
    if made not in names:
        raise ValueError(f"不认识的颜色空间 {made}")
    turn = {"lin_rec709": np.eye(3), "acescg": np.linalg.inv(np.array(toon_code.AP1))}.get(made)
    if turn is None:
        raise ValueError(f"文件用的是 {names[made]}，请先把 Blender 的工作空间换成它再导入")

    def moved(color):
        rgb = Color(turn @ np.array(color[:3])).from_rec709_linear_to_scene_linear()
        return (*rgb, *color[3:])

    settings["light"]["light_color"] = moved(settings["light"]["light_color"])
    if settings["background"]:
        settings["background"] = moved(settings["background"])
    for surface in surfaces.values():
        for name in toon_mtlx.COLORS:
            surface["values"][name] = moved(surface["values"][name])
    for values in settings.get("extra", {}).values():
        for name in toon.EXTRA_COLORS:
            if name in values:
                values[name] = moved(values[name])
    for entry in todo.values():
        if entry.get("outline"):
            entry["outline"]["color"] = moved(entry["outline"]["color"])


def _read_look(path, scene):
    """The settings, the surfaces and the objects to restore. Checks the file before the scene is touched."""
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("请选择导出文件夹里的 look.json") from None
    kind = (settings.get("format"), settings.get("version")) if isinstance(settings, dict) else None
    if kind != ("mrelay-toon", 1):
        raise ValueError("不是 MRelay 卡通材质的导出文件")
    folder = path.parent
    todo, missing = {}, []
    try:
        _check_scene(settings)
        surfaces = toon_mtlx.parse(inside(folder / settings["materials"], folder).read_text(encoding="utf-8"))
        _check_surfaces(surfaces, folder)
        for values in settings.get("extra", {}).values():
            for name in values:
                if name not in toon.EXTRAS and name not in toon.EXTRA_COLORS:
                    raise ValueError(f"不认识的参数 {name}")
                _numbers(values, name, 3 if name in toon.EXTRA_COLORS else 1)
        for ramps in settings.get("ramps", {}).values():
            for name, source in ramps.items():
                if name not in (*toon.RAMP_SOCKETS, "Shade Table"):
                    raise ValueError(f"不认识的色带 {name}")
                if isinstance(source, (str, dict)):
                    file = source if isinstance(source, str) else source["file"]
                    if not inside(folder / file, folder).is_file():
                        raise ValueError(f"缺少贴图 {file}")
                    if name == "Shade Table" and isinstance(source, str):
                        _strip(_pack_image(inside(folder / file, folder), False))
                elif not 1 <= len(source) <= 32:  # Blender's own limit
                    raise ValueError(f"{name} 的色标数不对：{len(source)}")
                else:
                    for stop in source:
                        _numbers({"at": stop[0], "color": stop[1]}, "at")
                        _numbers({"at": stop[0], "color": stop[1]}, "color", 3)
        for name, entry in settings["objects"].items():
            for slot in entry["slots"]:
                index = slot["index"]
                if type(index) is not int or not 0 <= index < 32767:  # Blender's own limit
                    raise ValueError(f"{name} 的材质槽号不对：{index}")
                if slot.get("style", "cel") not in toon.STYLES:
                    raise ValueError(f"{name} 的风格不对：{slot['style']}")
                if slot["material"] not in surfaces or slot["part"] not in toon.PARTS:
                    raise ValueError(f"{name} 的材质 {slot['material']} 不在 MaterialX 文件里")
            _check_extras(entry)
            obj = scene.objects.get(name)
            if obj is None or obj.type not in SHAPES:
                missing.append(name)
            else:
                todo[obj] = entry
        _match_space(settings, surfaces, todo)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"look.json 不完整：{error}") from None
    if not todo:
        raise ValueError(f"场景里没有文件写的物体：{'、'.join(missing[:8])}")
    return settings, surfaces, todo, missing


def _restore_light(ctx, light, background):
    defaults = {p.name: p.default for p in LIGHT_PARAMS}
    _light(ctx, defaults | {"background": defaults["background"] if background else ""})
    sun = bpy.data.objects[SUN]
    aim = Vector(light["light_direction"])
    sun.matrix_world = Matrix.LocRotScale(aim * 5, aim.to_track_quat("Z", "Y"), None)
    sun.data.color = light["light_color"]
    if background:
        back = next(n for n in ctx.scene.world.node_tree.nodes if n.type == "BACKGROUND")
        back.inputs["Color"].default_value = background


def _restore_material(current, slot, surface, procedural, extra, ramps, folder):
    if npr_node(current):  # nodes added to it since are kept, and so is the way back to the original
        mat = current.copy()
        mat[PART] = slot["part"]
        _upgrade(mat.node_tree, npr_node(mat))
    else:
        mat = _convert(current, slot["part"])[0]
    mat[STYLE] = slot.get("style", "cel")
    core = npr_node(mat)
    for name, value in surface["values"].items():
        socket = core.inputs[name]
        socket.default_value = (*value, 1.0) if socket.type == "RGBA" else value
    for name, value in extra.items():
        core.inputs[name].default_value = (*value, 1.0) if name in toon.EXTRA_COLORS else value
    _load_textures(mat, surface["textures"], procedural, folder)
    _load_maps(mat, surface["textures"], folder)

    for name in toon.RAMP_SOCKETS:
        toon_nodes.clear_ramp(mat.node_tree, core.inputs[name])
        if name in ramps:
            source = ramps[name]
            if isinstance(source, (str, dict)):  # a name alone is how the first files said it
                linear = isinstance(source, dict) and bool(source["linear"])
                file = source["file"] if isinstance(source, dict) else source
                source = _pack_image(inside(folder / file, folder), linear)
            toon_nodes.feed_ramp(mat.node_tree, core.inputs[name], source)
    table = ramps.get("Shade Table")
    setup = table["setup"] if isinstance(table, dict) else None
    table = table["file"] if isinstance(table, dict) else table
    _feed_table(mat, _pack_image(inside(folder / table, folder), False) if table else None, setup)
    if slot["part"] == "hair" or slot.get("bare"):
        _bare_color(mat)
    return mat


def _restore_extras(scene, obj, entry, todo):
    outline, through, fur = (entry.get(k) for k in ("outline", "through", "fur"))
    for name, wanted in ((toon_nodes.THROUGH, through), (toon_nodes.FUR, fur)):
        if not wanted and name in obj.modifiers:
            obj.modifiers.remove(obj.modifiers[name])
    if outline:
        style = {k: outline[k] for k in (*LINE, "reference")}
        color = None if outline.get("local") else outline["color"]
        _add_outline(scene, obj, outline["width"], color, **style)
    if through:
        face = scene.objects.get(through["face"]) if through["face"] else None
        length = through["distance"] / _scale(obj)
        named = scene.objects.get(through.get("hair") or "")
        veil = _veil(bpy.context, named.name) if named in todo else None
        mask = dict(zip(("Hair", "Mask", "Mask UV"), veil or (None, None, ""), strict=True))
        _node_modifier(obj, toon_nodes.through_group(), Length=length, Face=face, **mask)
        _set_input([obj], "Through Alpha", through["alpha"])
    if fur:
        _node_modifier(obj, toon_nodes.fur_group(), Length=fur["length"] / _scale(obj))
        _set_input([obj], "Fur Density", fur["density"])


def _import(ctx, v):
    path = Path(bpy.path.abspath(v["file"])).expanduser().resolve()
    settings, surfaces, todo, missing = _read_look(path, ctx.scene)
    _restore_light(ctx, settings["light"], settings["background"])
    toon_nodes.core_group()
    made, extra = {}, settings.get("extra", {})
    for obj, entry in todo.items():
        _strip_outline(obj)
        _keep_rest(obj)
        for slot in entry["slots"]:
            index, name = slot["index"], slot["material"]
            while len(obj.material_slots) <= index:
                obj.data.materials.append(None)
            target = obj.material_slots[index]
            key = (name, target.material)  # each original must find its own way back
            if key not in made:
                own = settings.get("procedural", {}).get(name, [])
                made[key] = _restore_material(
                    target.material,
                    slot,
                    surfaces[name],
                    own,
                    extra.get(name, {}),
                    settings.get("ramps", {}).get(name, {}),
                    path.parent,
                )
            _show(obj, index, made[key])
            _hide_backs(made[key], obj, index)
    # Only now: eyes that show through look at the material of the hair.
    for obj, entry in todo.items():
        _restore_extras(ctx.scene, obj, entry, todo)
    _follow_head(ctx, todo)
    if settings["post"]:
        _post(ctx, _plain_post(settings["post"]))
    else:
        _drop_post(ctx.scene)
    lines = settings.get("lines")
    here = [
        o.name
        for o in map(ctx.scene.objects.get, lines["objects"].split(",") if lines else ())
        if o is not None and o.type == "MESH"
    ]
    if not lines:
        toon_lines.remove(ctx.scene)
    if here and ctx.scene.camera:
        _draw_lines(ctx, lines | {"objects": ",".join(here)})
    message = f"已还原 {len(todo)} 个物体、{len(made)} 个材质"
    if lines and not ctx.scene.camera:
        message += "；场景里没有相机，勾线没有还原"
    elif lines and not here:
        message += "；要勾线的物体都不在场景里，勾线没有还原"
    if missing:
        message += f"；场景里没有：{'、'.join(missing[:8])}"
    return Result(True, message, {"objects": [o.name for o in todo], "missing": missing})


def _layers(top, trail=()):
    """(the collections down to it, layer collection) for all below one."""
    for child in top.children if top else ():  # a scene never shown has none yet
        yield (*trail, child.collection), child
        yield from _layers(child, (*trail, child.collection))


def _leave_scene(scene, obj):
    """Takes an object out of one scene. A collection another scene shows too is swapped for a copy here."""
    elsewhere = {c for s in bpy.data.scenes if s != scene for c in s.collection.children_recursive}
    switches = ("exclude", "hide_viewport", "holdout", "indirect_only")
    was = {
        layer.name: {way: [getattr(c, k) for k in switches] for way, c in _layers(layer.layer_collection)}
        for layer in scene.view_layers
    }
    origin = {}

    def leave(group):
        if obj.name in group.objects:
            group.objects.unlink(obj)
        for child in list(group.children):
            if obj.name not in child.all_objects:
                continue
            if child in elsewhere:
                own = child.copy()  # holds the same objects and collections
                origin[own] = child
                group.children.unlink(child)
                group.children.link(own)
                child = own
            leave(child)

    leave(scene.collection)
    if origin:  # a new collection comes with everything switched on
        for layer in scene.view_layers:
            for way, c in list(_layers(layer.layer_collection)):
                values = was[layer.name].get(tuple(origin.get(g, g) for g in way))
                for key, value in zip(switches, values or (), strict=False):
                    setattr(c, key, value)


def _hide_sun(scene):
    """Takes the key light out of a scene, not out of the file: other scenes' toon materials may follow it."""
    sun = scene.objects.get(SUN)
    if sun:
        _leave_scene(scene, sun)


def _drop_lamp(scene, lamp):
    """Takes a lamp out of a scene, and out of the file once no collection holds it."""
    _leave_scene(scene, lamp)
    if not lamp.users_collection:
        data = lamp.data
        bpy.data.objects.remove(lamp)
        if not data.users:
            bpy.data.lights.remove(data)


def _remove(ctx, v):
    scene = ctx.scene
    everything = not v["objects"].strip()
    objects = (
        [o for o in scene.objects if o.type in SHAPES] if everything else _targets(ctx, v["objects"], SHAPES)
    )
    count = 0
    for obj in objects:
        _strip_outline(obj)
        if RESTED in obj:
            obj.add_rest_position_attribute = bool(obj[RESTED])
            del obj[RESTED]
        for name in (toon_nodes.THROUGH, toon_nodes.FUR):
            mod = obj.modifiers.get(name)
            if mod is not None:
                obj.modifiers.remove(mod)
        for index, mat in enumerate(_materials(obj)):
            if npr_node(mat):
                _put_back(obj, index, mat.get(SOURCE))
                count += 1
        _drop_face_layer(obj)
    if everything:
        toon_lines.remove(scene)
        _drop_post(scene)
        for mark in [o for o in scene.objects if HEAD in o]:
            bpy.data.objects.remove(mark)
        _restore_quality(scene)
        saved = scene.get(SAVED)
        if saved is not None:
            world = scene.world
            scene.world = scene.get("mrelay_npr_world")
            if _own_world(world) and not world.users:
                bpy.data.worlds.remove(world)
            scene.render.engine = saved["engine"]
            scene.view_settings.view_transform = saved["view"]
            scene.view_settings.look = saved["look"]
            scene.view_settings.exposure = saved.get("exposure", scene.view_settings.exposure)
            scene.eevee.use_raytracing = saved.get("mirrors", scene.eevee.use_raytracing)
        for key in (SAVED, VIEW, TAKEN_SUN, "mrelay_npr_world"):
            if key in scene:
                del scene[key]
        for rim in [o for o in scene.objects if o.type == "LIGHT" and (o.get(RIM) or o.name == RIM)]:
            _drop_lamp(scene, rim)
        _hide_sun(scene)
    return Result(True, f"已还原 {count} 个材质槽", {"restored": count})


@contextmanager
def scratch(ctx, name):
    """A scene of its own to build and render in. What was made meanwhile and nothing uses goes with it."""
    keep = ctx.window.scene if ctx.window else None
    kinds = ("objects", "meshes", "lights", "cameras", "worlds")
    known = {kind: set(getattr(bpy.data, kind)) for kind in (*kinds, "materials")}
    scene = bpy.data.scenes.new(name)
    try:
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            yield bpy.context
    finally:
        bpy.data.scenes.remove(scene)
        for kind in (*known, "materials"):  # materials twice: toon ones hold their source
            for item in set(getattr(bpy.data, kind)) - known[kind]:
                if not item.users:
                    getattr(bpy.data, kind).remove(item)
        if keep:
            ctx.window.scene = keep


def _borrow_sun(here):
    """Lights a scratch scene with the key light the materials are tuned under, or a plain one."""
    sun = bpy.data.objects.get(SUN)
    if sun and bpy.data.node_groups.get(toon_nodes.LIGHT):
        here.scene.collection.objects.link(sun)
    else:
        _light(here, {p.name: p.default for p in LIGHT_PARAMS} | {"background": ""})


def _dress_presets(here, style):
    for part in toon.PARTS:
        names = ",".join(o.name for o in here.scene.objects if o.name.startswith(f"{part}."))
        _apply(here, {"objects": names, "part": part, "style": style, "outline": 0.0, "outline_color": ""})


def _balls(ctx, v):
    root = prefs.project_root()
    path = inside(root / "lookdev" / f"balls-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}.png", root)
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for obj in _npr_objects(ctx, v["objects"], SHAPES) if v["objects"].strip() else ():
        chosen |= {m.name: m for m in _materials(obj) if npr_node(m)}
    shown, chosen_view = ctx.scene.view_settings, VIEW in ctx.scene
    with scratch(ctx, "MRelay 材质球") as here:
        scene = here.scene
        toon_balls.build(scene, chosen or toon_balls.presets())
        if chosen_view:  # shown the way the picture will be
            for name in ("view_transform", "look", "exposure"):
                setattr(scene.view_settings, name, getattr(shown, name))
        _borrow_sun(here)
        if not chosen:
            _dress_presets(here, v["style"])
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=scene.name)
    return Result(True, f"材质球已渲染：{path}", {"file": str(path)})


STYLE_PARAM = Param(
    "style",
    "enum",
    "风格：cel 赛璐璐，硬边分色；pbr 为 NPR+PBR（《明日方舟：终末地》一类），"
    "沿用原材质的金属度和粗糙度，有真实反射",
    default="cel",
    choices=toon.STYLES,
)
OBJECTS = Param("objects", "str", "物体名，逗号分隔；留空用选中的", default="")
LIGHT_PARAMS = (
    Param(
        "azimuth",
        "float",
        "方位角，0 为正前方（-Y），正值转向角色左侧",
        default=0.7,
        min=-6.3,
        max=6.3,
        subtype="ANGLE",
    ),
    Param("elevation", "float", "高度角", default=0.75, min=-1.5, max=1.5, subtype="ANGLE"),
    Param("color", "str", "主光颜色 #RRGGBB", default="#FFFFFF"),
    Param("from_light", "str", "照抄这盏灯的朝向和颜色（可选）", default=""),
    Param("background", "str", "背景色 #RRGGBB；留空不动世界、引擎和色彩管理", default="#C9CEDA"),
)

for _op in (
    Operation(
        id="lookdev.toon_character",
        label="三渲二一键处理",
        description="把导入的角色一次处理好：换材质、布主光、去掉脸上的脏影、眼睛透过刘海、暗部跟环境色；"
        "最后列出还要手动处理的地方",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为场景里所有可渲染的模型", default=""),
            STYLE_PARAM,
            Param(
                "outline", "float", "描边宽度，占总高的千分比；0 为不描边", default=1.5, min=0.0, max=100.0
            ),
            Param(
                "studio",
                "bool",
                "布光：主光放到斜前方，没有别的灯时背后补轮廓光，pbr 再加影调；场景已有卡通主光时不动",
                default=True,
            ),
        ),
        run=_character,
        effect="writes_files",
        ask=True,  # left empty it changes every model of the scene
    ),
    Operation(
        id="lookdev.toon_quality",
        label="出图画质",
        description="出成片前用：eevee 是高画质实时渲染；cycles 用光线追踪算影子和反射，边缘最干净，较慢；"
        "restore 恢复原来的渲染设置",
        params=(
            Param("engine", "enum", "渲染器", default="eevee", choices=("eevee", "cycles", "restore")),
            Param("samples", "int", "采样数；0 为默认 128", default=0, min=0, max=4096),
        ),
        run=_quality,
    ),
    Operation(
        id="lookdev.toon_apply",
        label="换成卡通材质",
        description="按部位（皮肤、脸、头发、布料、金属、眼、眉）换成三渲二材质，保留原贴图和颜色，加描边；"
        "没有主光时自动补上。重复运行只刷新参数",
        params=(
            OBJECTS,
            Param("part", "enum", "部位；auto 按名字判断", default="auto", choices=("auto", *toon.PARTS)),
            STYLE_PARAM,
            Param(
                "outline",
                "float",
                "描边宽度，占这批物体总高的千分比；0 为不描边",
                default=2.0,
                min=0.0,
                max=100.0,
            ),
            Param("outline_color", "str", "描边颜色 #RRGGBB；留空跟着各处贴图的颜色压暗", default=""),
        ),
        run=_apply,
    ),
    Operation(
        id="lookdev.toon_light",
        label="布卡通主光",
        description="放一盏带自阴影的主光，所有卡通材质跟着它走；可照抄场景里已有的灯",
        params=LIGHT_PARAMS,
        run=_light,
    ),
    Operation(
        id="lookdev.toon_outline",
        label="调描边粗细",
        description="改描边的宽度和粗细变化，不动材质：尖端收细、背光面加粗、远近保持粗细，也可以手绘权重",
        params=(
            OBJECTS,
            Param("width", "float", "宽度，占角色总高的千分比；0 为去掉", default=2.0, min=0.0, max=100.0),
            Param("color", "str", "颜色 #RRGGBB；留空跟着各处贴图的颜色压暗", default=""),
            Param("taper", "float", "发梢、指尖等薄处收细的程度", default=LINE["taper"], min=0.0, max=1.0),
            Param("light", "float", "受光面变细、背光面变粗的程度", default=LINE["light"], min=0.0, max=1.0),
            Param(
                "distance",
                "float",
                "镜头拉远拉近时保持画面粗细的程度",
                default=LINE["distance"],
                min=0.0,
                max=1.0,
            ),
            Param("paint", "bool", "建一个顶点组，用权重绘制手动控制粗细", default=False),
        ),
        run=_outline,
    ),
    Operation(
        id="lookdev.toon_lines",
        label="笔触勾线",
        description="用 Blender 自带的 Line Art 勾线：外轮廓、内轮廓、结构线各用一支笔，"
        "两端有笔压，可画隐藏线。替换描边壳；按当前相机计算，较慢",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为全部卡通材质的网格，眼睛眉毛除外", default=""),
            Param("width", "float", "外轮廓宽度，占角色总高的千分比", default=4.0, min=0.01, max=100.0),
            Param("color", "str", "线的颜色 #RRGGBB", default="#4A1E14"),
            Param(
                "crease",
                "float",
                "两个面夹角小于它才画折角线",
                default=2.1,
                min=0.0,
                max=3.14159,
                subtype="ANGLE",
            ),
            Param("taper", "float", "两端收细的程度", default=0.8, min=0.0, max=1.0),
            Param("wobble", "float", "手抖的程度", default=0.0, min=0.0, max=1.0),
            Param("overshoot", "float", "线头出头的长度，按线宽的倍数", default=0.0, min=0.0, max=50.0),
            Param("hidden", "bool", "把被挡住的线画成虚线", default=False),
        ),
        run=_draw_lines,
    ),
    Operation(
        id="lookdev.toon_balls",
        label="渲染材质球",
        description="把卡通材质渲染成一张材质球对照图：每列一种材质，三行分别是主光、加一盏蓝灯、有东西投影。"
        "不写物体名时渲染全部部位的预设；不改当前场景",
        params=(
            Param("objects", "str", "取这些物体上的材质，逗号分隔；留空为全部预设", default=""),
            STYLE_PARAM,
        ),
        run=_balls,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.toon_through",
        label="眼眉透刘海",
        description="让眼睛和眉毛半透明地显示在刘海前面，跟随当前相机",
        params=(
            OBJECTS,
            Param(
                "distance",
                "float",
                "往镜头方向让出的距离（米），要越过刘海；0 为按脸宽估算",
                default=0.0,
                min=0.0,
                max=100.0,
            ),
            Param("face", "str", "脸的物体名，用来挡住眼皮后面的部分；留空按名字找", default=""),
            Param(
                "hair",
                "str",
                "刘海的物体名：它底色贴图的透明通道越低，眼睛透出越多；留空自动找，none 不用贴图",
                default="",
            ),
            Param(
                "alpha",
                "float",
                "眼睛盖在刘海上最多多浓；贴图的透明通道只管哪里透。0 为自动，等于 0.45；1 会完全盖住头发",
                default=0.0,
                min=0.0,
                max=1.0,
            ),
        ),
        run=_through,
    ),
    Operation(
        id="lookdev.toon_fur",
        label="加毛发壳层",
        description="沿法线叠 8 层镂空壳做短毛，用于毛领、耳朵、尾巴",
        params=(
            OBJECTS,
            Param("length", "float", "毛长（米）", default=0.02, min=0.0, max=10.0),
            Param("density", "float", "疏密，越大越细", default=60.0, min=1.0, max=2000.0),
        ),
        run=_fur,
    ),
    Operation(
        id="lookdev.toon_post",
        label="整帧后处理",
        description="在合成器里加泛光、曝光、影调、饱和度和暗角",
        params=(
            Param("bloom", "float", "泛光", default=0.25, min=0.0, max=1.0),
            Param("exposure", "float", "曝光（档）", default=0.0, min=-10.0, max=10.0),
            Param("saturation", "float", "饱和度", default=1.05, min=0.0, max=2.0),
            Param("vignette", "float", "暗角", default=0.15, min=0.0, max=1.0),
            Param(
                "tone",
                "float",
                "影调：0 不动颜色，赛璐璐用；1 压沉暗部、收住高光，让皮肤不过曝，pbr 用",
                default=0.0,
                min=0.0,
                max=1.0,
            ),
        ),
        run=_post,
    ),
    Operation(
        id="lookdev.toon_maps",
        label="贴脸部阴影图和反射图",
        description="脸部阴影图（SDF）决定灯转到哪里时脸的哪一块变暗；反射图（MatCap）给金属和亮面统一的反光。"
        "写 none 去掉",
        params=(
            OBJECTS,
            Param(
                "face_map",
                "path",
                "脸部阴影图：灰度；照哪一侧的灯画的会自动认出，另一侧左右翻转",
                default="",
            ),
            Param("matcap", "path", "反射图：一张球面反光图，中灰为不变", default=""),
            Param("strength", "float", "强度", default=1.0, min=0.0, max=1.0),
        ),
        run=_maps,
        ask=True,
    ),
    Operation(
        id="lookdev.toon_face_sdf",
        label="烘焙脸部阴影图",
        description="自动找眼睛、鼻子、嘴，给这张脸画一张 16 位阴影图（SDF）并接上：眼下三角光、鼻影、唇影、"
        "脸颊的明暗交界随灯光转动连续移动。不动原有的 UV；大小写 0 就是不要这一块",
        params=(
            OBJECTS,
            Param("triangle", "float", "眼下三角光的大小；0 为没有", default=1.0, min=0.0, max=1.8),
            Param("nose", "float", "鼻影和鼻梁亮块的大小；0 为没有", default=1.0, min=0.0, max=1.8),
            Param("lip", "float", "唇下阴影的大小；0 为没有", default=1.0, min=0.0, max=1.8),
            Param(
                "edge",
                "float",
                "额头和脸颊的明暗交界随脸型弯曲的程度；0 为直线",
                default=1.0,
                min=0.0,
                max=1.5,
            ),
            Param("triangle_move", "float", "三角光上下挪，占脸高的比例", default=0.0, min=-0.2, max=0.2),
            Param("nose_move", "float", "鼻影上下挪，占脸高的比例", default=0.0, min=-0.2, max=0.2),
            Param("lip_move", "float", "唇影上下挪，占脸高的比例", default=0.0, min=-0.2, max=0.2),
            Param(
                "uv",
                "enum",
                "own 另建一层 UV 专门放阴影图，最干净；original 烘焙到脸原有的 UV，给别的引擎用",
                default="own",
                choices=("own", "original"),
            ),
            Param("resolution", "enum", "图片边长", default="1024", choices=("512", "1024", "2048", "4096")),
            Param(
                "supersample",
                "enum",
                "超采样，越大越细越慢：阴影场画细几倍，original 每个像素还多次采样，4K 选 4 等于 16K 缩下来",
                default="2",
                choices=("1", "2", "4"),
            ),
            Param("format", "enum", "png 为 16 位；exr 为 32 位浮点", default="png", choices=("png", "exr")),
            Param("remove", "bool", "去掉烘焙的阴影图和它的 UV 层", default=False),
        ),
        run=_face_sdf,
        ask=True,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.toon_ramp",
        label="色带和阴影配色",
        description="色带决定明暗交界处的颜色，比如皮肤交界处的橙红；高光色带决定头发高光的颜色；"
        "阴影配色表给每种底色配一种暗部颜色。写 none 去掉，留空不改",
        params=(
            OBJECTS,
            Param("ramp", "path", "明暗色带：skin、hair、cloth 用自带的，或者选图片，左暗右亮", default=""),
            Param("mask", "bool", "色带图片的透明通道决定哪里算亮部", default=False),
            Param("shine", "path", "头发高光色带图片：横向是高光强弱，纵向从侧面到正面", default=""),
            Param("table", "path", "阴影配色表图片：横排方块，比如 1024×32", default=""),
            Param("strength", "float", "强度", default=1.0, min=0.0, max=1.0),
            Param(
                "keep_hue",
                "float",
                "鲜艳颜色的暗部保留自己的色相，灰白色仍用统一的暗部色；-1 为不改",
                default=-1.0,
                min=-1.0,
                max=1.0,
            ),
        ),
        run=_ramp,
        ask=True,
    ),
    Operation(
        id="lookdev.toon_pack",
        label="换上材质包",
        description="材质包是一个文件夹：贴图加一份 pack.json，写明哪个部位用哪张图的哪个通道，以及材质参数。"
        "贴图尺寸和位深不限，换自己的图只改 pack.json",
        params=(
            Param("folder", "path", "材质包文件夹，或里面的 pack.json", required=True),
            Param("objects", "str", "给哪些物体，逗号分隔；留空为所有卡通材质的物体", default=""),
        ),
        run=_pack,
    ),
    Operation(
        id="lookdev.toon_metal",
        label="按颜色认金属",
        description="一张贴图里又有布又有金时，点选金属的颜色，接近它的地方按金属渲染",
        params=(
            OBJECTS,
            Param("color", "str", "金属的颜色 #RRGGBB，从贴图上取", default="#E0B060"),
            Param("range", "float", "认多宽；0 为关掉", default=0.25, min=0.0, max=1.0),
        ),
        run=_metal,
    ),
    Operation(
        id="lookdev.toon_metal_kind",
        label="换一种金属",
        description="真实金属：没有漫反射，只靠反光显形。底下有宽窄两层高光、拉丝、金属漆碎片、清漆、旧化和氧化色膜；"
        "还没有卡通材质的物体会先换成金属材质",
        params=(
            OBJECTS,
            Param(
                "kind",
                "enum",
                "gold 金、silver 银、copper 铜、chrome 镀铬、steel 拉丝钢、iron 黑铁、bronze 旧青铜、"
                "titanium 烧蓝钛、paint 金属漆。底色有贴图时保留贴图",
                default="gold",
                choices=tuple(toon.METALS),
            ),
            Param("real", "float", "0 是画出来的卡通金属，1 是完全真实的金属", default=1.0, min=0.0, max=1.0),
        ),
        run=_metal_kind,
    ),
    Operation(
        id="lookdev.toon_shadows",
        label="自身阴影和近处阴影",
        description="分开管三种投影：物体投在自己身上的（鼻子投在脸上）可以减弱，别的物体投来的（头发投在脸上）不变；"
        "眼皮、刘海、领口这类贴得很近的东西可以补一道窄阴影",
        params=(
            OBJECTS,
            Param("self_shadow", "float", "自己投在自己身上的阴影；0 为没有", default=1.0, min=0.0, max=1.0),
            Param("near", "float", "近处阴影的强度；0 为关掉", default=0.0, min=0.0, max=1.0),
            Param(
                "length",
                "float",
                "多近才算近处（米）；0 为按物体高度估算",
                default=0.0,
                min=0.0,
                max=100.0,
            ),
        ),
        run=_shadows,
    ),
    Operation(
        id="lookdev.toon_light_group",
        label="灯只照选中的物体",
        description="让几盏灯只照指定的卡通材质物体，例如只给头发打一盏轮廓光；别的灯和别的物体不受影响",
        params=(
            Param("lamps", "str", "灯的物体名，逗号分隔", required=True),
            Param("objects", "str", "只照这些物体，逗号分隔；写 all 恢复成照所有物体", required=True),
        ),
        run=_light_group,
    ),
    Operation(
        id="lookdev.toon_ambient",
        label="暗部跟随环境色",
        description="按场景 World 的颜色给卡通材质的暗部染色，支持任何 World 节点和 HDRI；皮肤和脸只跟一点。"
        "换了 World 要重跑",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为全部卡通材质的物体", default=""),
            Param("amount", "float", "跟随多少；0 为不跟", default=0.5, min=0.0, max=1.0),
        ),
        run=_ambient,
    ),
    Operation(
        id="lookdev.toon_head",
        label="明暗跟着头转",
        description="脸、头发、眼睛的明暗跟随头部骨骼转动。"
        "toon_apply 会自动找名叫 head、头 的骨骼，找不到时在这里指定",
        params=(
            OBJECTS,
            Param("armature", "str", "骨架物体名；留空自动找", default=""),
            Param("bone", "str", "头部骨骼名", default=""),
        ),
        run=_head,
        ask=True,
    ),
    Operation(
        id="lookdev.toon_color",
        label="设色彩管理",
        description="切换画面显示（标准、ACES 1.3、ACES 2.0）、计算用的工作空间和 ACES 成片格式",
        params=(
            Param(
                "view",
                "enum",
                "画面显示：standard 颜色和画的一样；aces1、aces2 为电影曲线；keep 不变",
                default="aces2",
                choices=("aces2", "aces1", "standard", "keep"),
            ),
            Param(
                "exposure",
                "float",
                "选 ACES 时的显示曝光（档）；电影曲线会压暗画面，提 1 档左右接近原来的明暗",
                default=1.0,
                min=-10.0,
                max=10.0,
            ),
            Param(
                "working",
                "enum",
                "工作空间，整个文件共用，已有颜色一起换算；keep 不变",
                default="keep",
                choices=("keep", "acescg", "rec709"),
            ),
            Param(
                "output",
                "enum",
                "成片格式：aces 为 ACES2065-1 的 16 位 EXR，交给调色；keep 不变",
                default="keep",
                choices=("keep", "aces"),
            ),
        ),
        run=_color,
    ),
    Operation(
        id="lookdev.toon_export",
        label="导出 MaterialX",
        description="把卡通材质写成 MaterialX（look.mtlx，含 OpenPBR 备用版）和贴图，描边、透刘海、毛发、"
        "主光、后处理写进 look.json，"
        "另有网页用的 toon.glsl、虚幻用的 toon.ush、画面显示表 view.cube 和预览网页，存到项目 lookdev 下",
        params=(Param("objects", "str", "物体名，逗号分隔；留空为全部卡通材质的物体", default=""),),
        run=_export,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.toon_import",
        label="从 MaterialX 还原",
        description="读回导出的 look.json 和 look.mtlx，按物体名还原材质、描边、主光和后处理",
        params=(Param("file", "path", "导出文件夹里的 look.json", required=True),),
        run=_import,
    ),
    Operation(
        id="lookdev.toon_remove",
        label="还原原材质",
        description="换回原来的材质并去掉描边、透刘海和毛发壳；不写物体名时连主光、背景和后处理一起还原",
        params=(OBJECTS,),
        run=_remove,
    ),
):
    REGISTRY.add(_op)
