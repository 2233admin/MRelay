# SPDX-License-Identifier: GPL-3.0-only
"""The scene painted backgrounds are judged by: a cottage by a pond in a field of flowers, below a mountain.

The layout is measured from a still with scene.match_camera: pixels of a 2000 by 1125 picture, dropped onto
the planes they lie in. So a render lies on top of that still and only the painting differs. The still itself
is not part of the repository. Everything is made here out of boxes, grids and tiles.
"""

from __future__ import annotations

import math
import random
from itertools import pairwise

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, noise

from ..scene import match, match_ops
from . import painted, toon
from .pencil_scene import _add, _made

SIZE = (2000, 1125)
# Edges of the cottage and its terrace: x along the wall with the door, y along the end wall. The origin is
# the foot of the corner between them, and the terrace lies at height 0.
EDGES = {
    "x": (
        (840, 517, 1160, 603),
        (577, 652, 742, 703),
        (784, 697, 1033, 780),
        (882, 660, 1153, 733),
        (578, 735, 742, 792),
        (1083, 380, 1197, 398),
    ),
    "y": (
        (1160, 603, 1438, 540),
        (1090, 787, 1230, 743),
        (577, 652, 740, 618),
        (1123, 800, 1242, 763),
        (742, 792, 773, 787),
    ),
    "z": (
        (1156, 610, 1157, 728),
        (863, 530, 863, 648),
        (1413, 553, 1416, 690),
        (742, 703, 742, 792),
        (577, 652, 578, 735),
    ),
}
CORNER = (1156, 730, 1156, 610)
TALL = 2.3  # of that corner, from terrace to eaves: taken from a door of ordinary height

GROUND, WATER = -0.6, -1.78
POND = (
    (-400, 752),
    (0, 745),
    (200, 738),
    (400, 728),
    (560, 742),
    (640, 700),
    (800, 740),
    (880, 800),
    (862, 838),
)
POND += ((800, 885), (650, 935), (540, 955), (400, 975), (200, 1003), (0, 1012), (-400, 1030))
RIVER = (
    (1400, 478),
    (1560, 462),
    (1700, 447),
    (2000, 425),
    (2500, 385),
    (2500, 488),
    (2000, 490),
    (1700, 489),
)
ISLE = (243, 952, 100, 19)  # middle and half widths
HIDDEN = 62  # how far below the seen edge of the near bank the water goes on, behind the grass
RIDGE = ((-300, 305), (0, 268), (200, 243), (400, 228), (700, 196), (1000, 170), (1300, 146), (1600, 110))
RIDGE += ((1800, 84), (2000, 56), (2300, 14))
PATHS = (
    (
        (1180, 815),
        (1300, 850),
        (1480, 885),
        (1640, 925),
        (1690, 965),
        (1650, 1030),
        (1590, 1100),
        (1540, 1200),
    ),
    ((660, 640), (580, 615), (560, 590), (640, 562), (720, 540), (745, 500), (790, 480)),
)
# Shadows of clouds: middle, half widths, in pixels.
SHADES = (
    (250, 385, 420, 62),
    (640, 385, 330, 48),
    (60, 505, 210, 50),
    (1650, 138, 560, 26),
    (560, 325, 420, 22),
)
KINDS = {"地": "草地", "墙": "灰泥", "顶": "瓦", "木": "木", "台": "石", "山": "岩", "水": "水", "云": "云"}
FLOWERS = (
    "#F4D4E2",
    "#F0C4DA",
    "#DDB9E2",
    "#EFA6CF",
    "#E0559F",
    "#C98FDB",
    "#FFE45A",
    "#FFF0B4",
    "#FBA82A",
    "#DE3148",
    "#3D4BB0",
    "#A6C4F4",
    "#FFF9E6",
)
KINDS |= {"框": "木", "角": "石", "雪": "岩", "窗": "灰泥"}
FLOOR = ((-12.3, 0.4, -4.6, 7.2), (-0.1, 1.9, -3.9, 0.5))  # where the house and the terrace stand


def view():
    lines = {axis: list(edges) for axis, edges in EDGES.items()}
    return match.solve(SIZE, lines, CORNER, "z", TALL)[0]


def _smooth(low, high, x):
    x = np.clip((x - low) / (high - low), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _line(points, x):
    p = np.array(points, float)
    return np.interp(x, p[:, 0], p[:, 1])


def _to_edge(points, line, closed=False):
    """Distance of plane points to a line of straight pieces; below 0 inside a closed one."""
    line = [np.asarray(p, float) for p in line]
    if closed:
        line.append(line[0])
    best, inside = np.full(len(points), np.inf), np.zeros(len(points), bool)
    for a, b in pairwise(line):
        way = b - a
        t = np.clip((points - a) @ way / (way @ way), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - a - t[:, None] * way, axis=1))
        if closed and a[1] != b[1]:
            cut = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
            inside ^= cut & (points[:, 0] < a[0] + (points[:, 1] - a[1]) / (b[1] - a[1]) * way[0])
    return np.where(inside, -best, best)


def _mat(name):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 1, 1, 1)
    return mat


def _wobble(points, size, seed):
    return np.array([noise.noise((x / size, y / size, seed)) for x, y in points])


def _heights(seen, flat):
    """The meadow over plane points: banks down to the water, an island, gentle waves."""
    rolls = 0.45 * _wobble(flat, 14.0, 0.0) + 0.12 * _wobble(flat, 3.0, 5.0)
    near_house = np.min([_to_edge(flat, _box(f), True) for f in FLOOR], axis=0)
    high = GROUND + rolls * _smooth(0.5, 8.0, near_house)
    high += 0.35 * _smooth(3.0, 0.0, near_house) * _smooth(2.0, 5.0, flat[:, 1])  # it banks up behind
    for line in (POND, RIVER):
        shore = seen.on_plane(_under(line), offset=WATER)[:, :2]
        off = _to_edge(flat, shore, True) + 0.25 * _wobble(flat, 1.5, 8.0)
        bank = _smooth(-0.1, 1.5, off) ** 0.6
        high = (WATER - 0.5) + (high - WATER + 0.5) * bank
    x, y, wide, deep = ISLE
    ends = seen.on_plane(((x, y), (x + wide, y), (x, y + deep)), offset=WATER)[:, :2]
    axes = np.stack((ends[1] - ends[0], ends[2] - ends[0]), 1)
    far = np.linalg.norm(np.linalg.solve(axes, (flat - ends[0]).T), axis=0)
    return np.maximum(high, np.where(far < 1.3, WATER + 0.62 * (1.0 - far**2), -99.0))


def _under(line):
    """The outline of a pond with its near side moved down to where the bank really starts."""
    middle = sum(y for _, y in line) / len(line)
    seen = (lambda x: x < 840, HIDDEN) if line is POND else (lambda x: x > 1300, 24)
    return [(x, y + (seen[1] if y > middle and seen[0](x) else 0)) for x, y in line]


def _box(f):
    a, b, c, d = f
    return ((a, c), (b, c), (b, d), (a, d))


def _ground(scene, seen):
    """A grid even in the picture and not on the ground, so it is as fine far away as it is near."""
    across, down = 420, 260
    u = np.linspace(-260, 2260, across)
    s = np.linspace(0, 1, down)
    top = _line(RIDGE, u)
    pixels = np.stack(
        (np.broadcast_to(u, (down, across)), top + (1330 - top) * s[:, None] ** 1.25), -1
    ).reshape(-1, 2)
    flat = seen.on_plane(pixels, offset=GROUND)[:, :2]
    high = _heights(seen, flat)
    points = np.column_stack((flat, high))
    away = points[:across, :2] - seen.place[:2]
    behind = np.column_stack((seen.place[:2] + away * 1.08, np.full(across, GROUND - 9.0)))
    points = np.concatenate((behind, points))
    mesh = bpy.data.meshes.new("地.0")
    k = np.arange(down * across).reshape(down, across)  # rows of the grid with the one behind the ridge
    faces = np.stack((k[:, :-1], k[:, 1:], k[:, 1:] + across, k[:, :-1] + across), -1).reshape(-1, 4)
    mesh.from_pydata(points.tolist(), [], faces[:, ::-1].tolist())
    mesh.materials.append(_mat("地"))
    obj = bpy.data.objects.new("地.0", mesh)
    scene.collection.objects.link(obj)
    mesh.shade_smooth()
    if mesh.polygons[len(faces) // 2].normal.z < 0:
        mesh.flip_normals()
    trodden = np.min([_to_edge(points[:, :2], seen.on_plane(p, offset=GROUND)[:, :2]) for p in PATHS], axis=0)
    path = _smooth(1.35, 0.35, trodden)
    under = np.min([_to_edge(points[:, :2], _box(f), True) for f in FLOOR], axis=0)
    path = np.where(under < -0.15, 1.5, path)
    path = np.where(points[:, 2] < WATER - 0.02, 1.5, path)
    mesh.attributes.new(painted.PATH, "FLOAT", "POINT").data.foreach_set("value", path.astype(np.float32))
    return obj


def _block(scene, name, low, high, bevel=0.03):
    """A box between two corners."""
    low, high = Vector(low), Vector(high)
    shape = _made("cube", size=1.0)
    bmesh.ops.scale(shape, verts=shape.verts, vec=high - low)
    if bevel:
        bmesh.ops.bevel(shape, geom=shape.edges[:], offset=bevel, segments=2, affect="EDGES", profile=0.5)
    return _add(scene, name, shape, [_mat(name.split(".")[0])], (low + high) / 2)


def _bar(scene, name, a, b, thick):
    a, b = Vector(a), Vector(b)
    shape = _made("cone", segments=10, radius1=thick, radius2=thick, depth=(b - a).length, cap_ends=True)
    obj = _add(scene, name, shape, [_mat(name.split(".")[0])], (a + b) / 2, smooth=True)
    obj.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()


def _tile(shape, frame, size, value, dice):
    """One tile with a broken lip at its lower end, -y."""
    each, down = (shape.verts.layers.float[name] for name in (painted.TILE, painted.LIP))
    columns, count = [], 5
    for k in range(count):
        x, lip = k / (count - 1) - 0.5, dice.uniform(-0.55, -0.41)
        column = []
        for y, z in ((lip, -0.5), (0.5, -0.5), (0.5, 0.5), (lip, 0.5)):
            vert = shape.verts.new(frame @ Vector((x * size[0], y * size[1], z * size[2])))
            vert[each], vert[down] = value, float(y < 0)
            column.append(vert)
        columns.append(column)
    for a, b in pairwise(columns):
        for k in range(4):
            shape.faces.new((a[k], a[k - 1], b[k - 1], b[k]))
    shape.faces.new(columns[0])
    shape.faces.new(columns[-1][::-1])


def _roof(scene, corners, left, right, dice):
    """A hipped roof laid with single tiles, a little crooked, and capped along the hips."""
    tops = [(left, right), (right, right), (right, left), (left, left)]
    shape = bmesh.new()
    for name in (painted.TILE, painted.LIP):
        shape.verts.layers.float.new(name)
    rows = 15
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        c, d = tops[k]
        along = (b - a).normalized()
        rise = (c + d) / 2 - (a + b) / 2
        out = along.cross(rise).normalized()
        up = out.cross(along)
        frame = Matrix((along, up, out)).transposed().to_4x4()
        shape.faces.new([shape.verts.new(p) for p in ((a, b, d, c) if c != d else (a, b, c))])
        for row in range(rows):
            f = (row + 0.5) / rows
            start, end = a.lerp(c, f), b.lerp(d, f)
            deep = rise.dot(up) / rows
            count = max(int((end - start).length / 0.42), 1)
            for j in range(count):
                s = (j + 0.5 + (0.25 if row % 2 else -0.25) * (0 < j < count - 1)) / count
                place = start.lerp(end, s) + out * (0.07 + dice.uniform(-0.015, 0.02))
                crook = Matrix.Rotation(dice.gauss(0, 0.03), 4, "Z") @ Matrix.Rotation(-0.13, 4, "X")
                wide = (end - start).length / count * dice.uniform(0.98, 1.03)
                size = (wide, deep * dice.uniform(1.18, 1.3), 0.1)
                _tile(shape, Matrix.Translation(place) @ frame @ crook, size, dice.random(), dice)
        run = c - a
        for j in range(24):  # caps along the hip, each riding on the one below
            place = a.lerp(c, (j + 0.4) / 24) + Vector((0, 0, 0.17))
            turn = run.to_track_quat("Y", "Z").to_matrix().to_4x4() @ Matrix.Rotation(-0.22, 4, "X")
            turn = turn @ Matrix.Rotation(dice.gauss(0, 0.08), 4, "Z")
            size = (dice.uniform(0.2, 0.27), run.length / 19, 0.13)
            _tile(shape, Matrix.Translation(place) @ turn, size, dice.uniform(1.0, 1.7), dice)
    for j in range(11):
        place = left.lerp(right, (j + 0.5) / 11) + Vector((0, 0, 0.13))
        turn = Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Rotation(-0.15, 4, "X")
        size = (0.28, (right - left).length / 9, 0.14)
        _tile(shape, Matrix.Translation(place) @ turn, size, dice.uniform(1.0, 1.7), dice)
    for a, b in pairwise((*corners, corners[0])):
        _bar(scene, f"框.檐{a.x:.1f}{a.y:.1f}", a - Vector((0, 0, 0.05)), b - Vector((0, 0, 0.05)), 0.05)
    bmesh.ops.recalc_face_normals(shape, faces=shape.faces[:])
    _add(scene, "顶.0", shape, [_mat("顶")], (0, 0, 0))


def _window(scene, name, low, high, axis, across, down):
    """Panes in a frame with bars, a little proud of the wall. axis: 0 if the wall runs along x."""
    low, high = Vector(low), Vector(high)
    _block(scene, f"窗.{name}", low, high, 0)
    out = Vector((0, -0.05, 0)) if axis == 0 else Vector((0.05, 0, 0))
    grow = out * 0.5
    side = Vector((1, 0, 0)) if axis == 0 else Vector((0, 1, 0))
    wide = (high - low).dot(side)
    for k in range(across + 1):
        at = low + side * wide * k / across
        thick = side * (0.05 if k in (0, across) else 0.025)
        far = Vector((at.x, at.y, high.z)) if axis == 0 else Vector((high.x, at.y, high.z))
        near = Vector((at.x, low.y, low.z)) if axis == 0 else Vector((low.x, at.y, low.z))
        a, b = near - thick + out, far + thick + grow
        _block(
            scene,
            f"框.{name}竖{k}",
            [min(p) for p in zip(a, b, strict=True)],
            [max(p) for p in zip(a, b, strict=True)],
            0.006,
        )
    for k in range(down + 1):
        z = low.z + (high.z - low.z) * k / down
        thick = 0.05 if k in (0, down) else 0.025
        a, b = low + out, high + grow
        a.z, b.z = z - thick, z + thick
        _block(
            scene,
            f"框.{name}横{k}",
            [min(p) for p in zip(a, b, strict=True)],
            [max(p) for p in zip(a, b, strict=True)],
            0.006,
        )


def _house(scene, seen, dice):
    """Each measure is the place where the ray of a pixel meets the wall, terrace or eaves it lies on."""

    def wall(*pixels):  # with the door
        return seen.on_plane(pixels, (0, 1, 0), 0.0)[:, ::2]

    def end(*pixels):
        return seen.on_plane(pixels, (1, 0, 0), 0.0)[:, 1:]

    def floor(*pixels, z=0.0):
        return seen.on_plane(pixels, offset=z)[:, :2]

    put = lambda *a, **k: _block(scene, *a, **k)  # noqa: E731
    left = wall((863, 590))[0][0]
    back = end((1414, 600))[0][0]
    put("墙.0", (left, 0, GROUND - 0.4), (0, back, TALL + 0.1), 0.05)
    over = 0.35
    corners = [
        Vector(seen.on_plane(((840, 513),), (0, 1, 0), -over)[0]),
        Vector(seen.on_plane(((1160, 598),), (0, 1, 0), -over)[0]),
        Vector(seen.on_plane(((1438, 538),), (1, 0, 0), over)[0]),
    ]
    corners.append(corners[0] + corners[2] - corners[1])
    middle = (corners[1].y + corners[2].y) / 2
    ridge = [Vector(p) for p in seen.on_plane(((1086, 384), (1194, 402)), (0, 1, 0), middle)]
    _roof(scene, corners, ridge[0], ridge[1], dice)
    stack = seen.on_plane(((1122, 341), (1143, 343), (1143, 390)), (0, 1, 0), middle - 0.35)
    deep = 0.62
    put(
        "墙.1",
        (stack[0][0], middle - 0.35, stack[2][2] - 0.8),
        (stack[1][0], middle - 0.35 + deep, stack[1][2]),
        0.03,
    )
    for k in range(8):  # quoins: long and short by turns
        z = k * 0.29
        put(
            f"角.{k}",
            (-0.02, -0.02, z),
            (0.025, 0.3 + 0.24 * (k % 2) + dice.uniform(-0.05, 0.05), z + 0.2),
            0.02,
        )
    # Door and windows.
    (a, _), (b, top) = wall((1045, 700), (1082, 590))
    for k in range(4):
        put(
            f"木.门{k}", (a + (b - a) * k / 4 + 0.01, -0.03, 0), (a + (b - a) * (k + 1) / 4, 0.02, top), 0.012
        )
    put("框.门左", (wall((1036, 650))[0][0], -0.1, 0), (a, 0.02, top + 0.08), 0.012)
    put("框.门上", (a, -0.1, top - 0.02), (b + 0.04, 0.02, top + 0.12), 0.012)
    (a, low), (b, high) = wall((922, 612), (963, 562))
    _window(scene, "前", (a, -0.05, low), (b, 0.02, high), 0, 4, 3)
    put("台.窗台", (a - 0.12, -0.16, low - 0.16), (b + 0.05, 0.02, low - 0.05), 0.015)
    (a, low), (b, high) = end((1326, 642), (1354, 600))
    _window(scene, "侧", (-0.02, a, low), (0.03, b, high), 1, 2, 2)
    # Terrace: a pier over the water, a walk along the wall, steps at the end.
    (x0, y0), (x1, y1), (_, y2), (_, y3) = floor((577, 652), (742, 703), (784, 697), (1033, 780))
    (_, far), (x4, _) = floor((740, 618), (1230, 743))
    front, walk = (y0 + y1) / 2, (y2 + y3) / 2
    put("台.0", (x0, front, WATER - 0.8), (x1, max(far, -0.4), 0), 0.05)
    put("台.1", (x1 - 0.1, walk, WATER - 0.8), (x4, 0.4, -0.005), 0.05)
    for k in range(2):
        put(
            f"台.阶{k}",
            (x4 - 0.1, walk + 0.35 * (k + 1), GROUND - 0.6),
            (x4 + 0.42 * (k + 1), 0.4, -0.27 * (k + 1)),
        )
    (near, _), (off, _), (m, high) = seen.on_plane(((620, 745), (671, 765), (645, 710)), (0, 1, 0), front)[
        :, ::2
    ]
    hole = _made("circle", cap_ends=True, segments=48, radius=1.0)
    arch = _add(
        scene, "洞.0", hole, [_mat("洞")], (m, front - 0.012, high - (off - near) / 2), (math.pi / 2, 0, 0)
    )
    arch.scale = ((off - near) / 2,) * 3
    # Railing: posts stand on the terrace, the rail joins their heads.
    feet = floor((694, 636), (729, 628), (756, 631), (780, 639), (810, 651), (840, 659), (884, 661))
    heads = []
    for k, ((x, y), row) in enumerate(zip(feet, (585, 576, 577, 588, 602, 606, 601), strict=True)):
        column = seen.project([(x, y, 0)])[0]
        tall = (column[1] - row) / (column[1] - seen.project([(x, y, 1)])[0][1])
        heads.append((x, y, tall))
        _bar(scene, f"框.杆{k}", (x, y, 0), (x, y, tall), 0.05)
    for k, (a, b) in enumerate(pairwise(heads)):
        _bar(scene, f"框.扶{k}", a, b, 0.045)
    # Bench.
    seat = 0.55
    (ax, ay), (bx, _) = floor((940, 658), (1000, 676), z=seat)
    put("木.凳", (ax, ay, seat - 0.1), (bx, ay + 0.55, seat), 0.02)
    for k, x in enumerate((ax + 0.15, bx - 0.35)):
        put(f"木.腿{k}", (x, ay + 0.06, 0), (x + 0.2, ay + 0.5, seat - 0.1), 0.015)


def _screen(scene, seen, name, box, far, count=(2, 2), shape=None):
    """A sheet filling a box of pixels at a distance; shape(u, v) gives how far each point comes forward."""
    x0, y0, x1, y1 = box
    u, v = np.meshgrid(np.linspace(0, 1, count[0]), np.linspace(0, 1, count[1]))
    pixels = np.stack((x0 + (x1 - x0) * u.ravel(), y0 + (y1 - y0) * v.ravel()), 1)
    out = -seen.turn[:, 2]
    rays = seen.rays(pixels)
    rays = rays / (rays @ out)[:, None]
    near = far - (shape(u.ravel(), v.ravel()) if shape else 0.0)
    points = seen.place + rays * np.broadcast_to(near, len(rays))[:, None]
    k = np.arange(count[0] * count[1]).reshape(count[1], count[0])
    faces = np.stack((k[1:, :-1], k[1:, 1:], k[:-1, 1:], k[:-1, :-1]), -1).reshape(-1, 4)
    mesh = bpy.data.meshes.new(name)
    middle = points.mean(0)
    mesh.from_pydata((points - middle).tolist(), [], faces.tolist())
    mesh.materials.append(_mat(name.split(".")[0]))
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    obj.location, obj.visible_shadow = middle, False
    scene.collection.objects.link(obj)
    return obj, pixels


def _backdrop(scene, seen):
    def crags(size, deep, slope, seed):
        def made(u, v):
            line = [
                noise.fractal(((a + slope * b) * size, b * size * 0.18, seed), 0.8, 2.0, 6)
                for a, b in zip(u, v, strict=True)
            ]
            return deep * np.array(line)

        return made

    _screen(scene, seen, "云.9", (-100, -60, 2100, 330), 900)
    cliff, _ = _screen(
        scene, seen, "山.0", (-120, -80, 760, 330), 520, (200, 110), crags(4.0, 34.0, 0.45, 2.0)
    )
    peak, _ = _screen(
        scene, seen, "雪.0", (1290, -60, 1800, 200), 700, (420, 240), crags(4.5, 30.0, -0.8, 7.0)
    )
    # The outline of the peak: what lies above it is folded down behind the edge.
    for obj, edge in (
        (peak, ((1290, 215), (1375, 130), (1470, 45), (1545, -25), (1620, -10), (1700, 60), (1800, 140))),
    ):
        points = np.array([obj.location + v.co for v in obj.data.vertices])
        at = seen.project(points)
        rough = 9 * _wobble(at / 26, 1.0, 4.0) + 5 * _wobble(at / 9, 1.0, 6.0)
        gone = at[:, 1] < _line(edge, at[:, 0]) + rough
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        bmesh.ops.delete(
            mesh, geom=[v for v, g in zip(list(mesh.verts), gone, strict=True) if g], context="VERTS"
        )
        mesh.to_mesh(obj.data)
        mesh.free()
    bank, pixels = _screen(scene, seen, "云.0", (-100, -60, 2100, 330), 420, (140, 40))
    x, y = pixels.T
    left = x - np.interp(y, (-60, 0, 60, 100, 140, 230), (640, 600, 545, 470, 420, 375))
    thick = np.clip(left / 90, -1.2, 1.0) * 0.35
    thin = _smooth(420, 60, np.abs(x - 1560)) * _smooth(190, 90, y)
    thick = thick - 1.3 * thin
    bank.data.attributes.new(painted.THICK, "FLOAT", "POINT").data.foreach_set(
        "value", thick.astype(np.float32)
    )
    scene.objects["云.9"].data.attributes.new(painted.THICK, "FLOAT", "POINT").data.foreach_set(
        "value", [0.6] * 4
    )
    return cliff


def plant(obj, picture):
    """Marks on the ground where the picture shows flowers, and of what colour; grass and light are not taken.

    picture: rows of sRGB from the top, 0 to 1, of the still the camera was matched to.
    """
    seen, (h, w) = view(), picture.shape[:2]
    points = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    at = seen.project(points) * (w / SIZE[0], h / SIZE[1])
    dry = points[:, 2] >= WATER + 0.35
    kinds = np.array([toon.linear(c)[:3] for c in FLOWERS])
    srgb = np.array([[int(c[k : k + 2], 16) / 255 for k in (1, 3, 5)] for c in FLOWERS])

    def look(spots):
        inside = (spots[:, 0] > 0) & (spots[:, 0] < w - 1) & (spots[:, 1] > 0) & (spots[:, 1] < h - 1)
        x, y = np.clip(spots, 0, (w - 1, h - 1)).astype(int).T
        color = picture[y, x, :3]
        red, green, blue = color.T
        top = np.maximum(color.max(1), 1e-4)
        grass = (green > 1.06 * red) & (green > 1.1 * blue)
        # The rim between a pink flower and the grass is a dull yellow; real yellow ones are bright and pure.
        dull = (red > blue * 1.25) & (green > blue * 1.25) & ((top < 0.86) | (blue > 0.62 * top))
        dull &= green > 0.6 * red
        pond = (green > 1.7 * red) & (blue > green)
        # Each is taken for the nearest of a few kinds of flower, by hue first and then by brightness.
        far = np.linalg.norm((color / top[:, None])[:, None] - (srgb / srgb.max(1)[:, None])[None], axis=2)
        far += 0.5 * np.abs(top[:, None] - srgb.max(1)[None])
        return kinds[far.argmin(1)], ~grass & ~dull & ~pond & inside & (top > 0.2) & dry

    data = np.column_stack(look(at))
    # Far off a corner of the grid stands for a stretch of the field: how much of that is in flower.
    steps = [(x * w / SIZE[0], y * h / SIZE[1]) for x in (-8, -4, 0, 4, 8) for y in (-3, 0, 3)]
    colors, blooms = zip(*(look(at + step) for step in steps), strict=True)
    count = np.maximum(np.sum(blooms, 0), 1)[:, None]
    own = data[:, :3].copy()
    mean = np.sum([c * b[:, None] for c, b in zip(colors, blooms, strict=True)], 0) / count
    mean = np.where(np.sum(blooms, 0)[:, None] > 0, mean, own)
    remote = np.linalg.norm(points - seen.place, axis=1) > 65
    data[remote] = np.column_stack((mean, np.mean(blooms, 0)))[remote]
    data = data.astype(np.float32)
    old = obj.data.attributes.get(painted.BLOOM)
    if old is not None:
        obj.data.attributes.remove(old)
    made = obj.data.attributes.new(painted.BLOOM, "FLOAT_COLOR", "POINT")
    made.data.foreach_set("color", data.ravel())


def shades(seen):
    """The shadows of clouds as painted.cloud_shadow takes them: middle, half widths, turn."""
    out = []
    for x, y, wide, deep in SHADES:
        a, b, c = seen.on_plane(((x, y), (x + wide, y), (x, y + deep)), offset=GROUND)[:, :2]
        way = b - a
        out.append((*a, float(np.linalg.norm(way)), float(np.linalg.norm(c - a)), math.atan2(way[1], way[0])))
    return ";".join(",".join(f"{n:.3f}" for n in one) for one in out)


def build(scene, width=1600):
    """Makes the scene with a sun and the measured camera; returns the objects by what they are painted as."""
    dice = random.Random(4)
    seen = view()
    camera = match_ops.set_camera(scene, seen)
    _ground(scene, seen)
    _house(scene, seen, dice)
    _backdrop(scene, seen)
    for k, line in enumerate((POND, RIVER)):
        shore = seen.on_plane(line, offset=WATER)[:, :2]
        low, high = shore.min(0) - 2, shore.max(0) + 2
        shape = bmesh.new()
        shape.faces.new([shape.verts.new((x, y, WATER)) for x, y in _box((low[0], high[0], low[1], high[1]))])
        _add(scene, f"水.{k}", shape, [_mat("水")], (0, 0, 0))

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 3.0, 0.02
    # From the far corner of the eaves to the tip of its shadow on the grass.
    tip = seen.on_plane(((1438, 540),), (1, 0, 0), 0.35)[0] - seen.on_plane(((1550, 685),), offset=GROUND)[0]
    sun.rotation_euler = Vector(tip).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    camera.data.clip_end = 3000.0
    world = scene.world = bpy.data.worlds.new("world")
    world.color = (0.10, 0.16, 0.22)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.eevee.use_raytracing = True
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.render.resolution_x, scene.render.resolution_y = width, width * 9 // 16
    dark = _mat("洞").node_tree
    dark.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.004, 0.012, 0.012, 1)
    bpy.context.view_layer.update()
    out = {}
    for obj in scene.objects:
        part = obj.name.split(".")[0]
        if obj.type == "MESH" and part in KINDS:
            out.setdefault(part, []).append(obj.name)
    return out
