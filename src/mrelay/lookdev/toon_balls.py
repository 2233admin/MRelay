# SPDX-License-Identifier: GPL-3.0-only
"""Material balls: every part under a key light, with a coloured lamp, and in a cast shadow."""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector

from . import toon, toon_nodes

COLORS = {
    "skin": "#F3C9B4",
    "face": "#F6D2C0",
    "hair": "#D9742E",
    "cloth": "#4C6FA8",
    "metal": "#C9A24E",
    "eye": "#5A8FD0",
    "brow": "#5A3428",
}
STEP = 2.6


def _ball(scene, name, mat, place, radius=1.0):
    mesh = bpy.data.meshes.new(name)
    shape = bmesh.new()
    bmesh.ops.create_uvsphere(shape, u_segments=96, v_segments=48, radius=radius)
    for face in shape.faces:
        face.smooth = True
    shape.to_mesh(mesh)
    shape.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = place
    scene.collection.objects.link(obj)


def stage(scene):
    """A plain grey backdrop and colours shown as they are."""
    world = scene.world = bpy.data.worlds.new("balls")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = toon_nodes.scene_color(
        toon.linear("#C9CEDA")
    )
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.use_raytracing = True
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"


def build(scene, materials):
    """materials: name -> material. One column each; rows: key light, plus a blue lamp, plus a small ball."""
    columns, rows = len(materials), 3
    for x, (name, mat) in enumerate(materials.items()):
        for row in range(rows):
            # Rows stand apart in depth, so the lamp of one does not reach the next.
            _ball(scene, f"{name}.{row}", mat, (x * STEP, row * 40.0, -row * STEP))
        _ball(scene, f"{name}.small", mat, (x * STEP + 0.6, 80.0 - 1.15, -2 * STEP + 0.6), 0.28)
        lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "POINT"))
        # From behind on the shaded side, where a second light belongs.
        lamp.data.energy, lamp.data.color = 250, (0.25, 0.5, 1.0)
        lamp.data.use_custom_distance, lamp.data.cutoff_distance = True, 6.0
        lamp.location = (x * STEP - 2.2, 40.0 + 0.6, -STEP - 1.0)
        scene.collection.objects.link(lamp)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type, camera.data.clip_end = "ORTHO", 500.0
    camera.data.ortho_scale = STEP * max(columns, rows)
    camera.location = Vector(((columns - 1) * STEP / 2, -50.0, -(rows - 1) * STEP / 2))
    camera.rotation_euler = (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    stage(scene)
    scene.render.resolution_x, scene.render.resolution_y = 240 * columns, 240 * rows


def presets():
    """A plain source material per part, for toon_apply to work from."""
    out = {}
    for part in toon.PARTS:
        mat = bpy.data.materials.new(part)
        surface = mat.node_tree.nodes["Principled BSDF"].inputs
        surface["Base Color"].default_value = toon_nodes.scene_color(toon.linear(COLORS[part]))
        surface["Roughness"].default_value = toon.preset(part, "pbr")["Roughness"]
        out[part] = mat
    return out
