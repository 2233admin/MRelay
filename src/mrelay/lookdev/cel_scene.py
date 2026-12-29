# SPDX-License-Identifier: GPL-3.0-only
"""A street at night out of boxes, balls and pipes: what cel animation shot on film is judged on here.

It holds what the look stands on: designated colours under a night sky, one big shadow on each form, thin
coloured lines at its edge, signs and lamps lit through a mask, and a dark painted background behind the cels.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import toon, toon_nodes
from .pencil_scene import _add, _made, _ring, _sphere

# Name: colour, what cel_paint is told besides.
CELS = {
    "头盔": ("#C8262C", {"highlight": 0.2, "tones": 2}),
    "面罩": ("#20303C", {"light": "#7FC8D8", "highlight": 0.55, "stretch": 0.55, "deep_start": 0.0}),
    "管子": ("#8C96A0", {"highlight": 0.22, "stretch": 1.0}),
    "箱子": ("#C98A2E", {"highlight": 0.0}),
    "罐子": ("#2F7C78", {"highlight": 0.2, "stretch": 1.0}),
    "地面": ("#4A5470", {"highlight": 0.0}),
}
LIGHTS = {"红牌": ("#FF2E1E", 0.45), "青牌": ("#28C8D8", 0.45), "黄灯": ("#FFC050", 1.4)}


def _flat(name, color, below=None):
    """Background paint: the same colour whatever the light, going over to another one down at the street."""
    mat = bpy.data.materials.new(name)
    t = toon_nodes._Tree(mat.node_tree)
    out = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    ink = t.node("ShaderNodeEmission", {"Color": toon_nodes.scene_color(toon.linear(color))})
    if below:
        high = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeNewGeometry").outputs["Position"]})
        share = t.step(high.outputs[2], -2.0, 7.0)
        t.put(ink.inputs["Color"], t.mix(share, toon.linear(below), toon.linear(color)))
    t.put(out.inputs["Surface"], ink.outputs[0])
    return mat


def _paint(name, color):
    mat = bpy.data.materials.new(name)
    surface = mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    surface.default_value = toon_nodes.scene_color(toon.linear(color))
    return mat


def _box(scene, name, mat, low, high, turn=(0, 0, 0)):
    low, high = Vector(low), Vector(high)
    shape = _made("cube", size=1.0, matrix=Matrix.Diagonal((*(high - low), 1.0)))
    return _add(scene, name, shape, [mat], (low + high) / 2, turn)


def _town(scene):
    """Towers in three depths, nearer ones darker, with lit windows in rows."""
    dice = random.Random(7)
    walls = [
        _flat(f"楼{k}", top, low)
        for k, (top, low) in enumerate(
            (("#131A34", "#34304E"), ("#1B2A4C", "#3E5470"), ("#26435F", "#5C8088"))
        )
    ]
    panes = [_flat("窗暖", "#D9A050"), _flat("窗冷", "#4C8C98"), _flat("窗暗", "#0C1424")]
    for depth in range(3):
        y, x = 14.0 + depth * 8.0, -22.0 - depth * 5
        while x < 22.0 + depth * 5:
            wide, high = dice.uniform(2.5, 5.0), dice.uniform(6.0, 11.0) + depth * 4.0
            _box(scene, "楼", walls[depth], (x, y, -3), (x + wide, y + 3, high))
            step = 0.62 + depth * 0.12
            for row in range(int((high + 1) / step)):
                for column in range(int((wide - 0.4) / step)):
                    if dice.random() < 0.42:
                        at = (x + 0.3 + column * step, y - 0.02, row * step - 1)
                        pane = panes[dice.choices((0, 1, 2), (3, 2, 4))[0]]
                        far = (at[0] + step * 0.55, y, at[2] + step * 0.4)
                        _box(scene, "窗", pane, at, far)
            x += wide + dice.uniform(0.1, 1.2)


def build(scene, width=1600):
    """Fills an empty scene. Gives {material name: objects} for the cels, and the same for the lights."""
    cels, lights = {n: [] for n in CELS}, {n: [] for n in LIGHTS}
    mats = {n: _paint(n, c) for n, (c, *_) in (CELS | LIGHTS).items()}

    def put(kind, obj):
        (cels if kind in cels else lights)[kind].append(obj)
        return obj

    put("头盔", _add(scene, "头盔", _sphere(1.5), [mats["头盔"]], (-2.1, 0, 0.55), (0.25, 0.1, -0.35), True))
    visor = _made("uvsphere", u_segments=96, v_segments=48, radius=1.56)
    gone = [v for v in visor.verts if not (-0.55 < v.co.z < 0.5 and v.co.y < -0.35)]
    bmesh.ops.delete(visor, geom=gone, context="VERTS")
    put("面罩", _add(scene, "面罩", visor, [mats["面罩"]], (-2.1, 0, 0.55), (0.25, 0.1, -0.35), True))
    crate = _made("cube", size=1.9)
    put("箱子", _add(scene, "箱子", crate, [mats["箱子"]], (1.0, 0.6, 0.0), (0, 0, 0.55)))
    can = _made("cone", cap_ends=True, segments=96, radius1=0.55, radius2=0.55, depth=1.5)
    put("罐子", _smooth_sides(_add(scene, "罐子", can, [mats["罐子"]], (1.15, 0.5, 1.7), smooth=False)))
    put(
        "管子",
        _add(scene, "圆环", _ring(1.15, 0.3), [mats["管子"]], (3.6, 0.2, 0.5), (1.35, 0.35, 0.2), True),
    )
    pipe = _made("cone", cap_ends=True, segments=96, radius1=0.35, radius2=0.35, depth=14.0)
    put(
        "管子",
        _smooth_sides(_add(scene, "长管", pipe, [mats["管子"]], (0, 3.2, 1.9), (0, math.pi / 2, 0.12))),
    )
    put("地面", _box(scene, "地面", mats["地面"], (-30, -6, -1.2), (30, 12, -0.95)))
    put("红牌", _box(scene, "红牌", mats["红牌"], (-7.2, 9, 2.4), (-6.0, 9.3, 7.4)))
    put("青牌", _box(scene, "青牌", mats["青牌"], (3.4, 10, 4.6), (7.4, 10.3, 5.5)))
    for k in range(5):
        lamp = _made("uvsphere", u_segments=32, v_segments=16, radius=0.17)
        put("黄灯", _add(scene, "黄灯", lamp, [mats["黄灯"]], (-9 + k * 4.4, 7.5, 3.4), smooth=True))
    _town(scene)
    for name, at, color, power in (
        ("红光", (-7, 2.5, 3.0), "#FF5038", 260),
        ("青光", (7.5, 1.0, 3.6), "#58E0F0", 200),
    ):
        lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, "POINT"))
        lamp.data.color, lamp.data.energy = toon.linear(color)[:3], power
        lamp.data.shadow_soft_size = 0.02
        lamp.location = at
        scene.collection.objects.link(lamp)
    camera = bpy.data.objects.new("相机", bpy.data.cameras.new("相机"))
    camera.location, camera.data.lens = (0.5, -15.5, 1.5), 40
    camera.rotation_euler = (math.pi / 2 + 0.035, 0, 0.0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    world = scene.world = bpy.data.worlds.new("夜")
    back = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    back.inputs["Color"].default_value = toon_nodes.scene_color(toon.linear("#1D3A4C"))
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.render.resolution_x, scene.render.resolution_y = width, round(width / 1.85)
    return cels, lights


def _smooth_sides(obj):
    """Round along the side, flat at the ends."""
    for face in obj.data.polygons:
        face.use_smooth = len(face.vertices) == 4
    return obj


def dress(run, cels, lights):
    """Lights, paints and outlines the street. run: calls an operation. Gives the objects with lines."""
    run("lookdev.toon_light", azimuth=0.6, elevation=0.7, background="")
    for kind, objects in cels.items():
        run("lookdev.cel_paint", objects=",".join(o.name for o in objects), hour="夜", **CELS[kind][1])
    names = ",".join(o.name for objects in cels.values() for o in objects)
    run("lookdev.material_post", objects=names, preset="80 年代电影")
    for kind, objects in lights.items():
        names = ",".join(o.name for o in objects)
        run("lookdev.cel_paint", objects=names, glow=LIGHTS[kind][1], simplify=0.0)
    drawn = [o for objects in cels.values() for o in objects]
    names = ",".join(o.name for o in drawn)
    pen = {"pressure": "平", "outline": 1.6, "inner": 1.0, "hard": 1.0, "intersection": 1.2}
    run("lookdev.pencil_lines", objects=names, color="#0C0A12", **pen)
    return drawn


def animate(scene, drawn, frames=24):
    """The ring rolls in and the helmet turns while the camera travels past."""
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 24
    ring = next(o for o in drawn if o.name == "圆环")
    for frame in (1, frames):
        done = (frame - 1) / (frames - 1)
        ring.location.x = 6.6 - 3.0 * done
        ring.rotation_euler.y = 0.35 - 3.0 * done
        ring.keyframe_insert("location", frame=frame)
        ring.keyframe_insert("rotation_euler", frame=frame)
        for part in (o for o in drawn if o.name in ("头盔", "面罩")):
            part.rotation_euler.z = -0.9 + 1.1 * done
            part.keyframe_insert("rotation_euler", frame=frame)
        scene.camera.location.x = -0.6 + 1.6 * done
        scene.camera.keyframe_insert("location", frame=frame)
