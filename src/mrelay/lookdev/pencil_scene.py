# SPDX-License-Identifier: GPL-3.0-only
"""The scene drawn lines are judged on: eight subjects, one per kind of line, under a fixed camera."""

from __future__ import annotations

import math
import random
from itertools import pairwise

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import toon, toon_nodes

STEP = 3.0
# Name, part of the toon presets, colour.
COLORS = {
    "球": ("cloth", "#E8A45C"),
    "方体": ("cloth", "#7FA6D6"),
    "相交": ("cloth", "#8CC7A1"),
    "上色": ("cloth", "#F2E3CF"),
    "下色": ("cloth", "#C8505A"),
    "尖角": ("cloth", "#B79AD8"),
    "遮挡": ("cloth", "#E7C65A"),
    "远近": ("cloth", "#86BFD0"),
    "猴头": ("skin", "#F3C9B4"),
}


def _place(column, row, depth=0.0):
    return Vector(((column - 1.5) * STEP, depth, (0.5 - row) * STEP))


def _add(scene, name, shape, mats, at, turn=(0, 0, 0), smooth=False):
    mesh = bpy.data.meshes.new(name)
    if smooth is not None:
        for face in shape.faces:
            face.smooth = smooth
    shape.to_mesh(mesh)
    shape.free()
    for mat in mats:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location, obj.rotation_euler = at, turn
    scene.collection.objects.link(obj)
    return obj


def _made(maker, **how):
    shape = bmesh.new()
    getattr(bmesh.ops, "create_" + maker)(shape, **how)
    return shape


def _sphere(radius):
    return _made("uvsphere", u_segments=96, v_segments=48, radius=radius)


def _ring(radius, tube, around=96, across=32):
    shape = bmesh.new()
    loops = []
    for k in range(around):
        spin = Matrix.Rotation(math.tau * k / around, 3, "Z")
        points = (math.tau * j / across for j in range(across))
        loops.append(
            [
                shape.verts.new(spin @ Vector((radius + tube * math.cos(a), 0, tube * math.sin(a))))
                for a in points
            ]
        )
    for k in range(around):
        for j in range(across):
            a, b = loops[k], loops[(k + 1) % around]
            shape.faces.new((a[j], b[j], b[(j + 1) % across], a[(j + 1) % across]))
    bmesh.ops.recalc_face_normals(shape, faces=shape.faces)
    return shape


def _leaf():
    """A bent sheet without thickness that ends in a point, like the tip of a lock of hair."""
    shape, rows = bmesh.new(), []
    for k in range(33):
        t = k / 32
        half, z = 0.42 * math.sin(math.pi * min(1.0, 0.15 + t * 0.85)) ** 0.8, 1.0 - 2.0 * t
        bend = 0.35 * math.sin(t * 4.0)
        half = 0.0 if k == 32 else half
        rows.append([shape.verts.new((bend + s * half, 0.25 * s * s, z)) for s in (-1, -0.5, 0, 0.5, 1)])
    for a, b in pairwise(rows):
        for j in range(4):
            shape.faces.new((a[j], b[j], b[j + 1], a[j + 1]))
    bmesh.ops.remove_doubles(shape, verts=shape.verts, dist=1e-6)
    return shape


def materials():
    out = {}
    for name, (part, color) in COLORS.items():
        mat = bpy.data.materials.new(name)
        surface = mat.node_tree.nodes["Principled BSDF"].inputs
        surface["Base Color"].default_value = toon_nodes.scene_color(toon.linear(color))
        surface["Roughness"].default_value = toon.preset(part, "cel")["Roughness"]
        out[name] = mat
    return out


def build(scene, width=1600):
    """Fills an empty scene; returns the objects. Lights and toon materials are the caller's."""
    m, tilt = materials(), (0.45, 0.0, 0.6)
    _add(scene, "球", _sphere(1.0), [m["球"]], _place(0, 0), smooth=True)
    _add(scene, "方体", _made("cube", size=1.45), [m["方体"]], _place(1, 0), tilt)
    _add(scene, "相交.球", _sphere(0.8), [m["相交"]], _place(2, 0) + Vector((-0.25, 0, 0.15)), smooth=True)
    _add(
        scene,
        "相交.方",
        _made("cube", size=1.05),
        [m["相交"]],
        _place(2, 0) + Vector((0.4, -0.25, -0.3)),
        tilt,
    )
    ball = _add(scene, "材质分界", _sphere(1.0), [m["上色"], m["下色"]], _place(3, 0), (0.5, 0.35, 0), True)
    for face in ball.data.polygons:  # a band and a cap, cut along the rows of the ball
        face.material_index = int(-0.45 < face.center.z < 0.2 or face.center.z > 0.85)
    _add(scene, "尖角.片", _leaf(), [m["尖角"]], _place(0, 1) + Vector((-0.45, 0, 0)), smooth=True)
    cone = _made("cone", cap_ends=True, segments=96, radius1=0.42, radius2=0.0, depth=1.9)
    _add(scene, "尖角.锥", cone, [m["尖角"]], _place(0, 1) + Vector((0.6, 0, 0)), (0.35, 0.2, 0))
    _add(scene, "遮挡.后", _sphere(0.75), [m["球"]], _place(1, 1, 1.2) + Vector((0.4, 0, 0.3)), smooth=True)
    _add(
        scene,
        "遮挡.环",
        _ring(0.62, 0.2),
        [m["遮挡"]],
        _place(1, 1) + Vector((-0.2, 0, -0.1)),
        (1.2, 0.3, 0),
        True,
    )
    # The same thing three times, each twice as far from the camera as the one before.
    eye = Vector((0, -22, 1.2))
    for k, (far, aside) in enumerate(((0.7, -0.75), (1.4, 0.35), (2.8, 0.95))):
        at = eye + (_place(2, 1) + Vector((aside, 0, -0.25 + 0.3 * k)) - eye) * far
        shape = _made("cube", size=0.8)
        extra = bmesh.ops.create_uvsphere(shape, u_segments=48, v_segments=24, radius=0.42)["verts"]
        bmesh.ops.translate(shape, verts=extra, vec=(0, 0, 0.55))
        for face in shape.faces:
            face.smooth = len(face.verts) == 3 or face.calc_area() < 0.1
        _add(scene, f"远近.{k}", shape, [m["远近"]], at, (0.3, 0, 0.6), None)
    monkey = _add(scene, "猴头", _made("monkey"), [m["猴头"]], _place(3, 1), (0.1, 0, -0.35), True)
    monkey.scale = (0.85, 0.85, 0.85)
    monkey.modifiers.new("细分", "SUBSURF").render_levels = 2
    monkey.modifiers["细分"].levels = 2

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.clip_end = 500.0
    camera.location = eye
    camera.rotation_euler = (-eye).to_track_quat("-Z", "Y").to_euler()
    camera.data.sensor_width, camera.data.lens = 36.0, 36.0 * eye.length / (4 * STEP + 0.4)
    scene.collection.objects.link(camera)
    scene.camera = camera
    world = scene.world = bpy.data.worlds.new("lines")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = toon_nodes.scene_color(
        toon.linear("#F4F1EA")
    )
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.render.resolution_x, scene.render.resolution_y = width, width * 9 // 16
    return [o for o in scene.objects if o.type == "MESH"]


# The painted landscape: what goes by which name, and the settings of pencil_zones that paint it.
PAINTED = {
    "云": {"colors": "#A9BEDD,#C9D8EC,#EDF3F9,#FFFFFF", "dabs": 0.5, "dab_size": 9.0, "ragged": 0.6},
    "远山": {"colors": "#4F7FA6,#6A9DB6,#86B9BC,#A3CDB6", "dabs": 0.8, "dab_size": 22.0},
    "草坡": {"colors": "#2E6B48,#4E9246,#7DB84C,#B4DA62", "dabs": 0.8, "dab_size": 7.0},
    "树": {"colors": "#1F4A48,#2F6B47,#5A9A43,#A9CC55", "dabs": 1.0, "dab_size": 4.0, "ragged": 1.1},
    "干": {"colors": "#3C2E33,#5C4338,#87634A,#B08A62", "dabs": 0.7, "dab_size": 4.0},
    "墙": {"colors": "#8E8FA8,#B9AFAE,#E3D3B8,#FBF0D6", "dabs": 0.3, "dab_size": 8.0},
    "顶": {"colors": "#6B2F3A,#93423C,#C25B41,#E0815A", "dabs": 0.5, "dab_size": 5.0},
    "窗": {"colors": "#2C3F55,#35506B,#4C7590,#7FAFC0", "dabs": 0.4, "dab_size": 4.0},
    "门": {"colors": "#4A2F2B,#6B4436,#8E5E42,#B27E55", "dabs": 0.4, "dab_size": 4.0},
}
GOUACHE = {"cuts": "0.3,0.5,0.72", "highlight": 0.0, "edge": 0.08}  # the same for all of them
LINED = ("墙", "顶", "干", "窗", "门")  # what stands in front is drawn, what lies behind is only painted


def _heap(scene, name, at, balls, middle, whole):
    """One object out of many balls, given as (place, radius).

    whole: how far the light falls on the heap as one mass around `middle` instead of on every ball.
    """
    shape = bmesh.new()
    for place, radius in balls:
        ball = bmesh.ops.create_icosphere(shape, subdivisions=3, radius=radius)["verts"]
        bmesh.ops.translate(shape, verts=ball, vec=place)
    heap = _add(scene, name, shape, [bpy.data.materials.new(name)], at, smooth=True)
    normals = [
        v.normal.lerp((v.co - Vector(middle)).normalized(), whole).normalized() for v in heap.data.vertices
    ]
    heap.data.normals_split_custom_set_from_vertices(normals)
    return heap


def _crown(scene, name, at, size, count, dice):
    """Leaves in clumps over an egg shape, evenly spread and none much larger than the next."""
    balls = [(Vector(), min(size) * 0.8)]
    for k in range(count):
        z = 1.0 - 1.75 * (k + 0.5) / count
        round_, flat = k * 2.39996, math.sqrt(1.0 - z * z)  # the golden angle keeps them from lining up
        out = dice.uniform(0.62, 0.92)
        place = Vector((flat * math.cos(round_) * size[0], flat * math.sin(round_) * size[1], z * size[2]))
        balls.append((place * out, dice.uniform(0.24, 0.38) * min(size)))
    return _heap(scene, name, at, balls, (0, 0, -0.3 * size[2]), 0.35)


def _cloud(scene, name, at, wide, high, dice):
    """Fair weather cloud: a level foot, towers of ever smaller puffs on top."""
    balls = []
    for _ in range(170):
        x = dice.uniform(-1.0, 1.0)
        top = (1.0 - x * x) * (0.65 + 0.35 * math.sin(5.0 * x + wide))
        up = dice.random() ** 0.8 * top
        radius = high * (0.2 - 0.12 * up) * dice.uniform(0.7, 1.15)
        balls.append(((x * wide, dice.uniform(-0.2, 0.2) * high, up * high + radius * 0.6), radius))
    cloud = _heap(scene, name, at, balls, (0, 0.6 * high, 0.1 * high), 0.5)
    cloud.visible_shadow = False
    return cloud


def _ground(x, y):
    """How high the meadow lies: it rolls, and climbs away from the viewer to a ridge."""
    away = max(0.0, y) / 26.0
    rolls = 0.35 * math.sin(0.32 * x + 0.5) * math.cos(0.3 * y) + 0.12 * math.sin(0.9 * x + 0.5 * y)
    return rolls + 2.6 * away * away + 1.1 * away * math.sin(0.17 * x + 2.2)


def _mountains(x, y):
    """Height over a strip of land; y runs from the near foot (0) to the ridge (12)."""
    ridge = 5.0 + 2.4 * math.sin(0.13 * x + 1.0) + 1.1 * math.sin(0.37 * x) + 0.4 * math.sin(1.1 * x + 2.0)
    return ridge * math.sin(math.pi / 2 * y / 12.0) + 0.5 * math.sin(0.8 * x + 0.5 * y)


def _land(scene, name, xs, ys, height, at=(0, 0, 0)):
    shape = _made("grid", x_segments=160, y_segments=80, size=0.5)
    for vert in shape.verts:
        x = xs[0] + (vert.co.x + 0.5) * (xs[1] - xs[0])
        y = ys[0] + (vert.co.y + 0.5) * (ys[1] - ys[0])
        vert.co = (x, y, height(x, y))
    return _add(scene, name, shape, [bpy.data.materials.new(name)], at, smooth=True)


def _sky(scene):
    shape = _made("grid", x_segments=1, y_segments=1, size=1.0)
    mat = bpy.data.materials.new("天")
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    place = t.node("ShaderNodeTexCoord").outputs["Object"]
    marks = t.node(
        "ShaderNodeTexNoise", {"Vector": t.vec("MULTIPLY", place, (3.0, 14.0, 1.0)), "Detail": 3.0}
    )
    up = t.node("ShaderNodeSeparateXYZ", {0: place}).outputs[1]
    up = t.math("ADD", up, t.math("MULTIPLY", t.math("SUBTRACT", marks.outputs[0], 0.5), 0.25))
    low, high = (toon.linear(c) for c in ("#CBE8EC", "#2F7FCB"))
    color = t.mix(t.step(up, -0.45, 0.75), low, high)
    t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeEmission", {0: color}).outputs[0]})
    sky = _add(scene, "天", shape, [mat], (0, 75, 14), (math.pi / 2, 0, 0))
    sky.scale, sky.visible_shadow = (60, 32, 1), False
    return sky


def _cottage(scene, at, turn):
    """Walls, a gable roof with eaves, a chimney, a door and windows."""
    base = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, "Z")

    def block(name, place, size):
        shape = _made("cube", size=1.0)
        bmesh.ops.scale(shape, verts=shape.verts, vec=size)
        mat = bpy.data.materials.new(name)
        _add(scene, name, shape, [mat], (0, 0, 0)).matrix_world = base @ Matrix.Translation(place)

    block("墙.0", (0, 0, 0.8), (3.2, 2.2, 2.4))
    block("墙.1", (0.9, 0.35, 3.0), (0.4, 0.4, 1.0))
    block("门.0", (-0.75, -1.1, 0.55), (0.7, 0.12, 1.5))
    for k, x in enumerate((0.15, 1.0)):
        block(f"窗.{k}", (x, -1.1, 1.05), (0.55, 0.1, 0.65))
    block("窗.2", (-1.6, 0.0, 1.05), (0.1, 0.6, 0.65))
    roof = bmesh.new()
    ends = [
        [roof.verts.new((x, y, z)) for y, z in ((-1.45, 1.85), (1.45, 1.85), (0, 3.2))] for x in (-1.95, 1.95)
    ]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        roof.faces.new((ends[0][a], ends[0][b], ends[1][b], ends[1][a]))
    roof.faces.new(ends[0])
    roof.faces.new(ends[1])
    bmesh.ops.recalc_face_normals(roof, faces=roof.faces)
    _add(scene, "顶.0", roof, [bpy.data.materials.new("顶")], (0, 0, 0)).matrix_world = base


def landscape(scene, width=1600):
    """A meadow, a tree, a cottage and summer clouds out of balls and boxes; returns the painted objects."""
    dice = random.Random(7)
    _sky(scene)
    for k, (x, z, wide, high) in enumerate(
        ((13, 9.5, 14, 13), (-20, 9, 12, 8), (-4, 9, 6, 3.5), (34, 9, 9, 6))
    ):
        _cloud(scene, f"云.{k}", (x, 66, z), wide, high, dice)
    _land(scene, "远山.0", (-45, 45), (0, 12), _mountains, (0, 42, 1.0))
    _land(scene, "草坡.0", (-34, 34), (-14, 30), _ground)
    trunk = _made("cone", segments=24, radius1=0.42, radius2=0.2, depth=4.4)
    _add(scene, "干.0", trunk, [bpy.data.materials.new("干")], (-4.4, 1.5, 1.9), (0, 0.06, 0), True)
    _crown(scene, "树.0", (-4.3, 1.5, 5.0), (2.7, 2.3, 2.0), 90, dice)
    for k, (x, y, r) in enumerate(
        ((-12, 21, 1.7), (-9.6, 22, 1.3), (-7.6, 23, 1.0), (12, 20, 1.7), (14.5, 21, 1.4), (6.6, 1.5, 0.6))
    ):
        _crown(scene, f"树.{k + 1}", (x, y, _ground(x, y) + 0.5 * r), (r * 1.25, r, r), 40, dice)
    _cottage(scene, (3.6, 5.0, _ground(3.6, 5.0)), 0.45)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.clip_end, camera.data.lens = 500.0, 38.0
    camera.location, camera.rotation_euler = (0, -13, 2.6), (math.pi / 2 + 0.1, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.render.resolution_x, scene.render.resolution_y = width, width * 9 // 16
    return [o for o in scene.objects if o.type == "MESH" and o.name.split(".")[0] in PAINTED]
