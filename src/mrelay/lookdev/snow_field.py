# SPDX-License-Identifier: GPL-3.0-only
"""A field of snow that keeps what touches it: footprints, writing with a stick, what sticks to a stocking.

The things that press in are followed through the frames of the scene once. For every place of the field is
kept when it gave way and how deep, twice at most, so any frame can be shown in any order without baking. Snow
is mostly air: it packs together under a foot, and only a little of it rises beside. What stands too steep
slides. Lumps that are thrown out fly as thrown things do and stay where they land.
"""

import contextlib
import math
import random

import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import coat, melt, real_size, snow, strokes, thick, toon_nodes, toon_ops
from . import stuff as goo

MARK, GROUP, VERSION = "mrelay_snow_field", "MRelay 雪地", 2
BITS, FALL = "MRelay 雪块", "MRelay 飘雪"
SNOW = "雪"
PLACE = "mrelay_patch_at"  # several patches can lie about, each at its own thing
TOP = "mrelay_pool_top"  # how high it lay before anything was in it
PACKED = "mrelay_packed"  # how far the snow is pressed together there now
REST = 6  # frames without a change, after which a press counts as another one
STEEP = 2.4  # how steep it can stand: about 67 degrees


@contextlib.contextmanager
def _only(ctx, wanted):
    """Lets the frames run without working out clothes, grains and the like that do not press."""
    off = []
    for obj in ctx.scene.objects:
        if obj not in wanted:
            off += [m for m in obj.modifiers if m.type == "NODES" and m.show_viewport]
    now = ctx.scene.frame_current
    for mod in off:
        mod.show_viewport = False
    try:
        yield
    finally:
        for mod in off:
            mod.show_viewport = True
        ctx.scene.frame_set(now)


def _tree(points, tris):
    """To cast rays at some triangles of a large mesh: takes along only the corners they have."""
    used, own = np.unique(tris, return_inverse=True)
    return BVHTree.FromPolygons(points[used].tolist(), own.reshape(-1, 3).tolist())


class Field:
    def __init__(self, low, high, cell, ground, deep):
        """lower() then says how much lower the snow lies from place to place."""
        self.low, self.cell, self.ground, self.deep = np.array(low), cell, ground, deep
        self.count = np.maximum(np.ceil((np.array(high) - low) / cell).astype(int) + 1, 4)
        nx, ny = self.count
        self.top, self.drop = np.full((ny, nx), deep), np.zeros((ny, nx))
        # Two presses each: when it begins, when it is done, how high the snow is then.
        self.first, self.last = np.full((2, ny, nx), np.nan), np.full((2, ny, nx), np.nan)
        self.after = np.full((2, ny, nx), deep)

    def lower(self, drop):
        self.top, self.drop = self.deep - drop, drop

    def under(self, points):
        """How deep in the snow each point is, below 0 above it; nan beside the field."""
        x, y = np.rint((points[:, :2] - self.low) / self.cell).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < self.count[0]) & (y < self.count[1])
        out = np.full(len(points), np.nan)
        x, y = x[inside], y[inside]
        out[inside] = self.deep - self.drop[y, x] - (points[inside, 2] - self.ground)
        return out

    def press(self, points, tris, frame):
        """One moment: pushes the snow down to the underside of what is in it. Gives back the cells moved."""
        z = points[:, 2] - self.ground
        near = np.flatnonzero(z[tris].min(axis=1) < self.deep)
        if not len(near):
            return None
        some = tris[near]
        flat = points[some][:, :, :2]
        a = np.maximum(np.floor((flat.min(axis=(0, 1)) - self.low) / self.cell).astype(int), 0)
        b = np.minimum(np.ceil((flat.max(axis=(0, 1)) - self.low) / self.cell).astype(int), self.count - 1)
        if (a > b).any():
            return None
        tree = _tree(points, some)
        up, below = Vector((0, 0, 1)), self.ground - 10 * self.deep
        moved = []
        for y in range(a[1], b[1] + 1):
            for x in range(a[0], b[0] + 1):
                at = self.low + np.array([x, y]) * self.cell
                hit = tree.ray_cast(Vector((at[0], at[1], below)), up)[0]
                if hit is None:
                    continue
                # Packed as hard as it goes there is still some of it left.
                high = max(hit.z - self.ground, 0.05 * self.deep)
                if high < self.top[y, x] - 1e-3 * self.deep:
                    self.top[y, x] = high
                    moved.append((y, x))
        if not moved:
            return None
        y, x = np.array(moved).T
        fresh = np.isnan(self.first[0, y, x])
        second = ~fresh & (
            ~np.isnan(self.first[1, y, x]) | (frame - np.nan_to_num(self.last[0, y, x]) > REST)
        )
        k = second.astype(int)
        begins = np.isnan(self.first[k, y, x])
        self.first[k[begins], y[begins], x[begins]] = frame
        self.last[k, y, x] = frame
        self.after[k, y, x] = self.top[y, x]
        return y, x

    def settle(self, rim, seed):
        """The heights after each press, with rims, slides and lumps, and when what lies beside goes along."""
        ny, nx = self.top.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        self.after[1] = np.where(np.isnan(self.first[1]), self.after[0], self.after[1])
        lump = np.array(
            [
                [
                    noise.noise(
                        (x * self.cell / (0.22 * self.deep), y * self.cell / (0.22 * self.deep), seed)
                    )
                    for x in range(nx)
                ]
                for y in range(ny)
            ]
        )
        reach = max(0.28 * self.deep / self.cell, 1.0)
        out, first, last = [], [], []
        for k in range(2):
            high = self.after[k].copy()
            for _ in range(int(self.deep / (STEEP * self.cell)) + 2):
                low = high.copy()
                low[1:] = np.minimum(low[1:], high[:-1] + STEEP * self.cell)
                low[:-1] = np.minimum(low[:-1], high[1:] + STEEP * self.cell)
                low[:, 1:] = np.minimum(low[:, 1:], high[:, :-1] + STEEP * self.cell)
                low[:, :-1] = np.minimum(low[:, :-1], high[:, 1:] + STEEP * self.cell)
                high = low
            beside = 1.5 * _blur(self.deep - high, reach)
            free = np.clip(1 - (self.deep - high) / (0.35 * self.deep), 0, 1)
            # Heaped up loosely: round lumps, no teeth.
            heap = _blur(free * beside * np.clip(0.6 + 0.8 * lump, 0.1, 1.2), max(0.35 * reach, 0.8))
            high = high + rim * heap * np.clip(2 * free, 0, 1)
            out.append(high)
            # What is beside a press moves when that does.
            its = (~np.isnan(self.first[k])).astype(float)
            share = its + 1e-3 * _blur(its, reach) + 1e-7 * _blur(its, 2.5 * reach)
            for into, when in ((first, self.first[k]), (last, self.last[k])):
                known = np.nan_to_num(when)
                all_ = its * known + 1e-3 * _blur(known, reach) + 1e-7 * _blur(known, 2.5 * reach)
                into.append(np.where(share > 1e-12, all_ / np.maximum(share, 1e-12), 1e9))
        return xx, yy, np.array(out), np.array(first), np.array(last), lump


def _blur(a, wide):
    """Spread by about so many cells."""
    size = max(math.ceil(2.5 * wide), 1)
    share = np.exp(-0.5 * (np.arange(-size, size + 1) / wide) ** 2)
    share /= share.sum()
    for axis in (0, 1):
        room = [(size, size) if k == axis else (0, 0) for k in (0, 1)]
        wider = np.pad(a, room, mode="edge")
        a = sum(
            s * np.take(wider, range(k, k + a.shape[axis]), axis=axis) for k, s in enumerate(share.tolist())
        )
    return a


def _shape(obj, deps):
    """(the points in the world, the triangles) as it is now."""
    shown = obj.evaluated_get(deps)
    mesh = shown.data
    mesh.calc_loop_triangles()
    co, tris = np.empty(3 * len(mesh.vertices)), np.empty(3 * len(mesh.loop_triangles), dtype=np.int64)
    mesh.vertices.foreach_get("co", co)
    mesh.loop_triangles.foreach_get("vertices", tris)
    world = np.array(shown.matrix_world)
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3], tris.reshape(-1, 3)


def _moves(obj):
    """Whether it can change from frame to frame."""
    seen = obj
    while seen:
        if seen.animation_data or seen.constraints or seen.modifiers:
            return True
        if seen.type == "MESH" and seen.data.shape_keys:
            return True
        seen = seen.parent
    return False


def _note(kept, depth, time):
    """Keeps when each corner first got in, and how deep it got."""
    kept[0][(depth > 0) & np.isnan(kept[0])] = time
    np.maximum(kept[1], depth, out=kept[1])


def follow(ctx, things, field, dice, crumbs, mm, tall, cuts):
    """Runs through the frames. Gives back what flies, and for each thing when each corner was in the snow
    and how deep; then the same two once more before and from each of the frames in cuts of that thing.

    tall takes how high each corner of each thing is, frame by frame; None if nobody wants to know.
    """
    scene, thrown = ctx.scene, []
    frames = range(scene.frame_start, scene.frame_end + 1)
    if not any(_moves(o) for o in things):
        frames = [scene.frame_current]
    before, touched, parts = {}, {}, {}
    for frame in frames:
        if len(frames) > 1:
            scene.frame_set(frame)
        deps = ctx.evaluated_depsgraph_get()
        for obj in things:
            points, tris = _shape(obj, deps)
            old = before.get(obj.name)
            if old is None or len(old) != len(points):
                old = points
            before[obj.name] = points
            if tall is not None:
                tall.setdefault(obj.name, []).append(points[:, 2].astype(np.float32))
            low = min(points[:, 2].min(), old[:, 2].min()) - field.ground
            if low > field.deep:
                continue
            into = np.minimum(points[:, 2], old[:, 2]) - field.ground < field.deep
            far = np.linalg.norm(points - old, axis=1)[into].max(initial=0.0)
            steps = min(max(math.ceil(far / (0.9 * field.cell)), 1), 48)
            for k in range(1, steps + 1):
                now = old + (points - old) * (k / steps)
                depth = np.nan_to_num(field.under(now), nan=-1.0)
                if (depth > 0).any():
                    time = frame - 1 + k / steps if len(frames) > 1 else 0.0
                    if obj.name not in touched:
                        fresh = [
                            [np.full(len(points), np.nan), np.zeros(len(points))]
                            for _ in range(1 + 2 * len(cuts.get(obj.name, ())))
                        ]
                        touched[obj.name] = fresh[0]
                        parts[obj.name] = {
                            cut: fresh[1 + 2 * j : 3 + 2 * j] for j, cut in enumerate(cuts.get(obj.name, ()))
                        }
                    _note(touched[obj.name], depth, time)
                    for cut, two in parts[obj.name].items():
                        _note(two[time >= cut], depth, time)
                cells = field.press(now, tris, frame - 1 + k / steps)
                if cells is None or not crumbs or len(frames) == 1:
                    continue
                push = (points - old)[into].mean(axis=0) * scene.render.fps / scene.render.fps_base
                want = crumbs * len(cells[0]) * (field.cell / mm) ** 2 * 0.012
                for _ in range(int(want) + (dice.random() < want % 1)):
                    j = dice.randrange(len(cells[0]))
                    spot = field.low + np.array([cells[1][j], cells[0][j]]) * field.cell
                    thrown.append((frame - 1 + k / steps, *spot, *push))
    return thrown, touched, parts


def fly(thrown, field, tops, last, dice, mm, fps):
    """Rows of (born, lands, from, speed, where it stays, size, dust): lumps and the dust between them."""
    rows, g = [], 9810 * mm
    for born, x, y, px, py, _ in thrown:
        dust = dice.random() < 0.6
        size = mm * (dice.uniform(0.35, 0.8) if dust else 1.0 + 3.2 * dice.random() ** 3)
        turn, quick = dice.random() * math.tau, mm * dice.uniform(60, 260) * (0.7 if dust else 1.0)
        carry = min(1.0, 700 * mm / max(math.hypot(px, py), 1e-9)) * dice.uniform(0.1, 0.55)
        vx = px * carry + quick * math.cos(turn)
        vy = py * carry + quick * math.sin(turn)
        vz = mm * dice.uniform(250, 850)
        pull = g * (0.22 if dust else 1.0)  # dust hangs in the air
        z = field.deep + 0.5 * size
        t = 2 * vz / pull
        end = np.array([x + vx * t, y + vy * t])
        cell = np.rint((end - field.low) / field.cell).astype(int)
        if (cell < 1).any() or (cell >= field.count - 1).any():
            continue
        stays = tops[1][cell[1], cell[0]] + 0.25 * size
        # It falls on for as far as the snow is lower there.
        t += max(math.sqrt(max(vz**2 + 2 * pull * (z - stays), 0)) - vz, 0) / pull
        end = np.array([x + vx * t, y + vy * t])
        lands = born + t * fps
        rows.append((born, lands, x, y, z, vx, vy, vz, pull, *end, stays, size, dust, dice.random()))
    return np.array(rows).reshape(-1, 15)


def group():
    """Shows the field as it is at the frame of the scene."""
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "深", "NodeSocketFloat", default=0.06, low=0.0, high=1e6)
    socket(tree, "一直是最后", "NodeSocketBool", default=False)
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math

    def own(name):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]

    frame = m(
        "ADD", t.node("GeometryNodeInputSceneTime").outputs["Frame"], m("MULTIPLY", i["一直是最后"], 1e8)
    )
    high = i["深"]
    for k in range(2):
        begin, end = own(f"from{k}"), own(f"till{k}")
        share = m(
            "DIVIDE",
            m("SUBTRACT", frame, m("SUBTRACT", begin, 1.0)),
            m("ADD", m("SUBTRACT", end, begin), 1.0),
        )
        share = m("MINIMUM", m("MAXIMUM", share, 0.0), 1.0)
        high = m("MULTIPLY_ADD", share, m("SUBTRACT", own(f"high{k}"), high), high)
    packed = m("DIVIDE", m("SUBTRACT", i["深"], high), m("MAXIMUM", i["深"], 1e-9), clamp=True)
    given = {"Geometry": i["Geometry"], "Name": PACKED, "Value": packed}
    body = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    # Untouched snow has waves and grain; what was trodden on is smooth.
    high = m("ADD", high, m("MULTIPLY", own("rough"), m("SUBTRACT", 1.0, m("MULTIPLY", packed, 0.8))))
    given = {"Geometry": body, "Offset": t.node("ShaderNodeCombineXYZ", {2: high}).outputs[0]}
    body = t.node("GeometryNodeSetPosition", given).outputs[0]
    # How thick it lies there now, for the material of what flows.
    thick_ = m("MAXIMUM", m("SUBTRACT", high, own("sunk")), 1e-7)
    given = {"Geometry": body, "Name": goo.DEEP, "Value": thick_}
    body = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    t.node("NodeGroupOutput", {0: t.node("GeometryNodeSetShadeSmooth", {0: body}).outputs[0]})
    return tree


def bits_group():
    """Lumps and dust in the air, and lying where they came down."""
    tree, new = toon_nodes._group(BITS, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "每秒几帧", "NodeSocketFloat", default=24.0, low=0.001, high=1e6)
    socket(tree, "料", "NodeSocketMaterial")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    age = m("DIVIDE", m("SUBTRACT", frame, own("born")), i["每秒几帧"])
    drop = t.node(
        "ShaderNodeCombineXYZ", {2: m("MULTIPLY", m("MULTIPLY", age, age), m("MULTIPLY", own("pull"), -0.5))}
    )
    air = vec(
        "ADD",
        vec("ADD", own("start", "FLOAT_VECTOR"), vec("SCALE", own("speed", "FLOAT_VECTOR"), age)),
        drop.outputs[0],
    )
    down = m("GREATER_THAN", frame, own("lands"))
    place = t.either(down, air, own("stays", "FLOAT_VECTOR"))
    points = t.node("GeometryNodeMeshToPoints", {"Mesh": i["Geometry"], "Position": place}).outputs[0]
    early = m("LESS_THAN", age, 0.0)
    points = t.node("GeometryNodeDeleteGeometry", {0: points, 1: early}, domain="POINT").outputs[0]
    lump = t.node("GeometryNodeMeshIcoSphere", {"Radius": 1.0, "Subdivisions": 3}).outputs[0]
    cloud = t.node("ShaderNodeTexNoise", {"Scale": 1.3, "Detail": 2.0}).outputs["Factor"]
    normal = t.node("GeometryNodeInputNormal").outputs[0]
    given = {"Geometry": lump, "Offset": vec("SCALE", normal, m("MULTIPLY_ADD", cloud, 1.6, -0.9))}
    lump = t.node("GeometryNodeSetPosition", given).outputs[0]
    lump = t.node("GeometryNodeSetShadeSmooth", {0: lump}).outputs[0]
    lump = t.node("GeometryNodeSetMaterial", {"Geometry": lump, "Material": i["料"]}).outputs[0]
    luck = own("luck")
    turn = t.node(
        "ShaderNodeCombineXYZ",
        {0: m("MULTIPLY", luck, 40.0), 1: m("MULTIPLY", luck, 97.0), 2: m("MULTIPLY", luck, 211.0)},
    ).outputs[0]
    given = {"Points": points, "Instance": lump, "Rotation": turn, "Scale": own("size")}
    t.node("NodeGroupOutput", {0: t.node("GeometryNodeInstanceOnPoints", given).outputs[0]})
    return tree


def crystal():
    """A star of six arms with side arms, lying flat, one unit across."""
    points, faces = [], []

    def bar(a, b, wide):
        a, b = np.array(a), np.array(b)
        side = np.array([a[1] - b[1], b[0] - a[0]]) / max(np.linalg.norm(b - a), 1e-9) * wide / 2
        first = len(points)
        points.extend([(*p, 0.0) for p in (a - side, b - side, b + side, a + side)])
        faces.append(tuple(range(first, first + 4)))

    for k in range(6):
        turn = np.array(
            [
                [math.cos(k * math.pi / 3), -math.sin(k * math.pi / 3)],
                [math.sin(k * math.pi / 3), math.cos(k * math.pi / 3)],
            ]
        )
        bar((0, 0), turn @ (0.5, 0), 0.05)
        for at, long in ((0.18, 0.1), (0.29, 0.14), (0.4, 0.08)):
            for up in (-1, 1):
                bar(turn @ (at, 0), turn @ (at + long * 0.5, up * long * 0.87), 0.035)
    return points, faces


def fall_group():
    """Flakes that sink and sway for ever: one that comes down begins again at the top."""
    tree, new = toon_nodes._group(FALL, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    for name, value in (("每秒几帧", 24.0), ("多高", 1.0), ("毫米", 0.001)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    socket(tree, "雪花", "NodeSocketObject")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    luck = t.node("GeometryNodeInputNamedAttribute", {0: "luck"}, data_type="FLOAT_VECTOR").outputs[0]
    a, b, c = t.node("ShaderNodeSeparateXYZ", {0: luck}).outputs
    clock = m("DIVIDE", t.node("GeometryNodeInputSceneTime").outputs["Frame"], i["每秒几帧"])
    fast = m("MULTIPLY", m("MULTIPLY_ADD", a, 300.0, 350.0), i["毫米"])
    high = m("SUBTRACT", m("MULTIPLY", b, i["多高"]), m("MULTIPLY", clock, fast))
    high = m("FLOORED_MODULO", high, i["多高"])
    sway = m("MULTIPLY", i["毫米"], 18.0)
    x = m(
        "MULTIPLY", sway, m("SINE", m("ADD", m("MULTIPLY", clock, m("ADD", c, 1.2)), m("MULTIPLY", a, 40.0)))
    )
    y = m(
        "MULTIPLY",
        sway,
        m("COSINE", m("ADD", m("MULTIPLY", clock, m("ADD", a, 0.9)), m("MULTIPLY", c, 40.0))),
    )
    off = t.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: high}).outputs[0]
    place = vec("ADD", t.node("GeometryNodeInputPosition").outputs[0], off)
    points = t.node("GeometryNodeMeshToPoints", {"Mesh": i["Geometry"], "Position": place}).outputs[0]
    flake = t.node("GeometryNodeObjectInfo", {0: i["雪花"]}).outputs["Geometry"]
    spin = {
        k: m("MULTIPLY_ADD", clock, m("SUBTRACT", s, 0.5), m("MULTIPLY", s, 6.3))
        for k, s in enumerate((b, c, a))
    }
    size = m("MULTIPLY", i["毫米"], m("MULTIPLY_ADD", c, 2.5, 2.0))
    given = {"Points": points, "Instance": flake, "Scale": size}
    given["Rotation"] = t.node("ShaderNodeCombineXYZ", spin).outputs[0]
    t.node("NodeGroupOutput", {0: t.node("GeometryNodeInstanceOnPoints", given).outputs[0]})
    return tree


def _clear(names=(), place=None):
    """Takes away the fields these things press, or all of them, and the water they left."""
    gone = [o for o in bpy.data.objects if MARK in o and (not names or set(names) & set(o[MARK].split("\n")))]
    if place is not None:
        gone = [o for o in gone if o.get(PLACE, place) == place]
    melt.dry(names, place)
    for old in gone:
        mesh, mats = old.data, [s for s in old.data.materials if s]
        bpy.data.objects.remove(old)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        for mat in mats:
            if not mat.users:
                bpy.data.materials.remove(mat)
    return len(gone)


def _new(ctx, name, points, faces, given, tree, mats, mark):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    ctx.scene.collection.objects.link(obj)
    for mat in mats:
        mesh.materials.append(mat)
    obj[MARK] = mark
    if tree:
        mod = obj.modifiers.new("雪", "NODES")
        mod.node_group = tree
        for item in tree.interface.items_tree:
            if item.in_out == "INPUT" and item.name in given:
                getattr(mod.properties.inputs, item.identifier).value = given[item.name]
    return obj


def _put(mesh, name, value, kind="FLOAT"):
    data = mesh.attributes.new(name, kind, "POINT").data
    data.foreach_set("value" if kind == "FLOAT" else "vector", np.asarray(value, dtype=float).ravel())


def _stick_on(ctx, obj, when, deep, field, much, stuff, mm, dice, still):
    """Leaves snow on what was in it: thin where it was pressed flat, lumps where it lay loose."""
    ground = thick._Ground(ctx, obj)
    first, depth = when
    if len(first) != len(ground.points):
        return None
    tris = np.array(ground.tris)
    wet = np.flatnonzero(~np.isnan(first[tris]).any(axis=1))
    if not len(wet):
        return None
    points = np.array([tuple(p) for p in ground.points])
    a, b, c = (points[tris[wet][:, k]] for k in range(3))
    area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2)
    start, end = ctx.scene.frame_start, ctx.scene.frame_end
    long = max(end - start, 1)
    head = 0.01 if still else 2.0 / long
    grains, shift = thick._Grains(ground), Vector([dice.uniform(-50, 50) for _ in range(3)])
    for _ in range(min(int(much * 0.34 * area[-1] / mm**2), 60000)):
        tri = tris[wet[int(np.searchsorted(area, dice.random() * area[-1]))]]
        u, v = dice.random(), dice.random()
        u, v = (1 - u, 1 - v) if u + v > 1 else (u, v)
        share = np.array([1 - u - v, u, v])
        place = Vector(share @ points[tri])
        deepest = float(share @ depth[tri])
        patch = noise.noise(place / (9 * mm) + shift) + 0.6 * noise.noise(place / (3 * mm) + shift)
        # Up the leg it gets less, and there only the odd lump holds.
        holds = min(deepest / (0.5 * deep), 1.0)
        if patch + 0.55 * holds < 0.34 * dice.uniform(0.7, 1.3):
            continue
        out = sum(
            (ground.normals[k] * s for k, s in zip(tri.tolist(), share.tolist(), strict=True)), Vector()
        )
        flat = 0.45 if out.z < -0.6 else 1.0  # the sole trod it flat
        size = mm * flat * (0.7 + 1.9 * max(patch, 0) * dice.random() ** 0.5)
        begins = 0.0 if still else (float(share @ first[tri]) - start) / long * (1 - 2 * head)
        grains.rows.append(
            (
                *(int(k) for k in tri),
                *share.tolist(),
                size,
                0.6 * mm + 0.3 * size,
                max(begins, 0.0),
                1.0,
                0.0,
                False,
                *(0.0,) * 6,
                *out.normalized(),
                0.0,
            )
        )
    if not grains.rows:
        return None
    made = thick._finish(ctx, obj, grains, f"沾的雪·{obj.name}", 0.7 * mm, head, stuff, None, 1.0)
    if not still:
        item = next(k for k in made.modifiers[-1].node_group.interface.items_tree if k.name == thick.HOW_MUCH)
        for frame, value in ((start, 0.0), (end, 1.0)):
            socket = getattr(made.modifiers[-1].properties.inputs, item.identifier)
            socket.value = value
            socket.keyframe_insert("value", frame=frame)
        for layer in made.animation_data.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"
    made[MARK] = "\n".join(sorted({obj.name}))
    return made


def _thaw(ctx, obj, made, first, tall, mm, seconds, still, place):
    """Lets what sticks to a thing melt, into the stocking if it wears one."""
    scene, mesh = ctx.scene, made.data
    start, end = scene.frame_start, scene.frame_end
    fps = scene.render.fps / scene.render.fps_base
    rows = np.empty((len(mesh.vertices), 9))
    for k, name in enumerate(("v0", "v1", "v2", "w0", "w1", "w2", "radius", "s")):
        value = np.empty(len(rows), dtype=np.int32 if k < 3 else np.float32)
        mesh.attributes[name].data.foreach_get("value", value)
        rows[:, k] = value
    begins = np.full(len(rows), float(start)) if still else start + rows[:, 7] * max(end - start, 1)
    rows[:, 7], rows[:, 8] = melt.times(rows[:, 6] / mm, begins, fps, seconds)
    melt.shrink(made, rows[:, 7], rows[:, 8])
    first = np.where(np.isnan(first), np.nan, start) if still else first
    return melt.soak(ctx, obj, rows, first, tall, range(start, end + 1), mm, seconds, place)


def _run(ctx, v):
    ctx.view_layer.update()
    names = [n.strip() for n in v["objects"].replace("，", ",").split(",") if n.strip()]
    if v["remove"]:
        return Result(True, "雪地清掉了", {"removed": _clear(names)})
    things = list(dict.fromkeys(toon_ops._targets(ctx, v["objects"], ("MESH",))))  # one named twice is one
    mark = "\n".join(o.name for o in things)
    if v["patch"] and not (v["wide"] and v["long"]):
        raise ValueError("只要一片雪的话，先用 wide 和 long 说它多大，用 at 说放在哪")
    place = v["at"] if v["patch"] else None
    wets = v["stuff"] == SNOW and v["melt"] and v["stick"]
    if v["patch"] and wets and melt.full(place, [o.name for o in things]):
        raise ValueError(f"一只丝袜最多记 {melt.MOST} 摊雪化的水：先用 remove 清掉几摊")
    mm, dice, scene = real_size.mm(ctx, 1.0), random.Random(v["seed"]), ctx.scene
    deep, cell = v["high"] * mm, v["fine"] * mm
    still = not any(_moves(o) for o in things)
    tall = {} if v["melt"] and v["stick"] else None
    with _only(ctx, things):
        if v["wide"] and v["long"]:
            middle, half = _place(v["at"]), np.array([v["wide"], v["long"]]) * mm / 2
            low, high = middle - half, middle + half
        else:
            low, high = _reach(ctx, things, v["ground"] + deep, still)
            low, high = low - 4 * deep, high + 4 * deep
        many = float(np.prod((high - low) / cell))
        if many > 1.5e6:
            raise ValueError(
                f"雪地要 {many / 1e4:.0f} 万个点，太多：把 fine 调大，或用 wide、long 和 at 圈小一点"
            )
        field = Field(low, high, cell, v["ground"], deep)
        drop = _verge(field, v["seed"]) if v["patch"] else np.zeros(field.top.shape)
        if v["patch"] and v["stuff"] != SNOW:
            drop = _blur(drop, 8 * mm / cell)  # a spilt pool has a round edge
        field.lower(drop)  # there a foot must come down farther
        flows = v["stick"] and v["stuff"] != SNOW
        cuts = {o.name: coat.cuts(o) for o in things} if flows else {}
        crumbs = v["crumbs"] if v["stuff"] == SNOW else 0.0
        thrown, touched, parts = follow(ctx, things, field, dice, crumbs, mm, tall, cuts)
    if not touched:
        raise ValueError("没有东西碰到雪：检查物体有没有低于雪面，或者 ground、high 是不是对")
    if v["stick"] and v["stuff"] != SNOW:
        for obj in things:
            if obj.name in touched and len(touched[obj.name][0]) != len(obj.data.vertices):
                raise ValueError(f"{obj.name} 的修改器会改点数，没法沾上：先应用修改器，或者把 stick 设成 0")
    _clear([o.name for o in things], place)  # only now: had it failed, the old ones would still be there
    # Shown lower by that much, the snow there is thin to begin with.
    field.after = np.minimum(field.after + drop, deep)
    xx, yy, tops, first, last, lump = field.settle(v["rim"], v["seed"])
    ny, nx = field.top.shape
    x, y = field.low[0] + xx * cell, field.low[1] + yy * cell
    ids = np.arange(nx * ny).reshape(ny, nx)
    faces = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], axis=-1).reshape(-1, 4)
    if v["stuff"] == SNOW:
        stuff = snow.material(mm, v["drawn"], PACKED)
        fine = stuff if v["drawn"] else snow.loose(mm)
    else:  # it flows together: no grains, no sharp edges
        stuff = fine = goo.material(ctx, v["stuff"])
        soft = 0.35 * deep / cell
        lump = _blur(lump, soft)
        tops = np.minimum(np.stack([_blur(t, soft) for t in tops]), deep * 1.6)
    flat = np.stack([x, y, np.full_like(x, v["ground"]) - drop], axis=-1).reshape(-1, 3)
    given = {"深": deep, "一直是最后": still}
    # Round it the snow goes on untouched, in a few large faces.
    around, wide = [], 6 * max(high - low)
    ring = np.concatenate([ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]])
    ring = ring[:0] if v["patch"] else ring
    away = flat[ring] + (flat[ring] - flat.mean(axis=0)) * (wide / max(high - low))
    for k in range(len(ring)):
        n = (k + 1) % len(ring)
        around.append((len(flat) + k, len(flat) + n, ring[n], ring[k]))
    flat = np.concatenate([flat, away])
    faces = np.concatenate([faces, np.array(around, dtype=faces.dtype).reshape(-1, 4)])
    made = [_new(ctx, "雪地", flat.tolist(), faces.tolist(), given, None, [stuff], mark)]

    def wider(value, rest):
        return np.concatenate([value.ravel(), np.full(len(ring), rest)])

    mesh = made[0].data
    for k in range(2):
        _put(mesh, f"from{k}", wider(first[k], 1e9))
        _put(mesh, f"till{k}", wider(last[k], 1e9))
        _put(mesh, f"high{k}", wider(tops[k], deep))
    edge = np.minimum(np.minimum(xx, nx - 1 - xx), np.minimum(yy, ny - 1 - yy)) * cell
    wave = _blur(lump, 2.5 * deep / cell / 2) * 0.7 * deep + lump * 0.006 * deep
    _put(mesh, "sunk", wider(drop, 0.0))
    _put(mesh, "rough", wider(wave * np.clip(edge / deep, 0, 1), 0.0))
    mod = made[0].modifiers.new("雪", "NODES")
    mod.node_group = group()
    for item in mod.node_group.interface.items_tree:
        if item.in_out == "INPUT" and item.name in given:
            getattr(mod.properties.inputs, item.identifier).value = given[item.name]
    made[0]["mrelay_stuff"], made[0][TOP] = v["stuff"], v["ground"] + deep
    fps = scene.render.fps / scene.render.fps_base
    rows = fly(thrown, field, np.maximum(tops - drop, 0), last, dice, mm, fps)
    if len(rows):
        given = {"每秒几帧": fps, "料": fine}
        bits = _new(ctx, "雪块", np.zeros((len(rows), 3)).tolist(), [], given, bits_group(), [fine], mark)
        for name, k in (("born", 0), ("lands", 1), ("pull", 8), ("size", 12), ("luck", 14)):
            _put(bits.data, name, rows[:, k])
        lift = np.array([0, 0, v["ground"]])
        _put(bits.data, "start", rows[:, 2:5] + lift, "FLOAT_VECTOR")
        _put(bits.data, "speed", rows[:, 5:8], "FLOAT_VECTOR")
        _put(bits.data, "stays", rows[:, 9:12] + lift, "FLOAT_VECTOR")
        made.append(bits)
    if v["falling"]:
        flake = bpy.data.objects.new("雪花", bpy.data.meshes.new("雪花"))
        points, faces = crystal()
        flake.data.from_pydata(points, [], faces)
        flake.data.materials.append(fine)
        flake[MARK] = mark
        room = max(12 * deep, 1200 * mm)
        spots = [
            (dice.uniform(low[0], high[0]), dice.uniform(low[1], high[1]), v["ground"] + deep)
            for _ in range(v["falling"])
        ]
        given = {"每秒几帧": fps, "多高": room, "毫米": mm, "雪花": flake}
        made.append(_new(ctx, "飘雪", spots, [], given, fall_group(), [], mark))
        _put(made[-1].data, "luck", [[dice.random() for _ in range(3)] for _ in spots], "FLOAT_VECTOR")
    wetted = 0
    if v["stick"] and v["stuff"] != SNOW:
        for obj in things:
            if obj.name in touched:
                got = touched[obj.name], parts[obj.name]
                coats = coat.put_on(ctx, obj, *got, v["stuff"], v["stick"], deep, v["at"], mm)
                for one in coats:
                    one[MARK] = mark
                made += coats
    elif v["stick"]:
        for obj in things:
            if obj.name in touched:
                one = _stick_on(ctx, obj, touched[obj.name], deep, field, v["stick"], fine, mm, dice, still)
                made += [one] if one else []
                if one and tall:
                    wetted += _thaw(
                        ctx,
                        obj,
                        one,
                        touched[obj.name][0],
                        tall[obj.name],
                        mm,
                        v["melt"],
                        still,
                        melt.WHOLE if place is None else place,
                    )
    ctx.view_layer.update()
    water = f"，化的水弄湿 {wetted} 只丝袜" if wetted else ""
    said = f"雪地 {nx}×{ny} 格，{len(rows)} 粒溅起来的雪{water}{real_size.note(ctx, things)}"
    if v["patch"]:
        for obj in made:
            obj[PLACE] = v["at"]
    return Result(True, said, {"objects": [o.name for o in made]})


def _verge(field, seed):
    """How much lower the snow is towards the rim of a patch; at the very rim it is under the ground."""
    ny, nx = field.top.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    wide = 0.16 * min(nx, ny) * field.cell
    across, along = np.abs(2 * xx / (nx - 1) - 1), np.abs(2 * yy / (ny - 1) - 1)
    round_ = (across**2.6 + along**2.6) ** (1 / 2.6)  # between a circle and a square
    edge = (1 - round_) * min(nx, ny) / 2 * field.cell / wide
    rag = [
        [
            noise.fractal((x * field.cell / wide * 0.7, y * field.cell / wide * 0.7, seed + 0.5), 1.0, 2.0, 6)
            for x in range(nx)
        ]
        for y in range(ny)
    ]
    share = np.clip(np.minimum(edge - 0.45 + 0.8 * np.array(rag), 8 * edge), 0, 1)
    return field.deep * 1.25 * (1 - share * (2 - share))


def _reach(ctx, things, top, still):
    """The part of the ground that the things come down to."""
    scene, low, high = ctx.scene, np.full(2, np.inf), np.full(2, -np.inf)
    frames = [scene.frame_current] if still else range(scene.frame_start, scene.frame_end + 1)
    for frame in frames:
        if not still:
            scene.frame_set(frame)
        deps = ctx.evaluated_depsgraph_get()
        for obj in things:
            points, _ = _shape(obj, deps)
            under = points[points[:, 2] < top][:, :2]
            if len(under):
                low, high = np.minimum(low, under.min(axis=0)), np.maximum(high, under.max(axis=0))
    if not np.isfinite(low).all():
        raise ValueError("没有东西碰到雪：检查物体有没有低于雪面，或者 ground、high 是不是对")
    return low, high


def _place(name):
    if not name.strip():
        return np.zeros(2)
    obj = bpy.data.objects.get(name.strip())
    if obj is None:
        raise ValueError(f"没有叫 {name} 的物体")
    return np.array(obj.matrix_world.translation[:2])


def _wood():
    mat = bpy.data.materials.new("木棍")
    t = toon_nodes._Tree(mat.node_tree)
    body = mat.node_tree.nodes["Principled BSDF"].inputs
    at = t.vec("MULTIPLY", t.node("ShaderNodeTexCoord").outputs["Object"], (90.0, 90.0, 9.0))
    grain = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0, "Detail": 6.0}).outputs["Factor"]
    t.put(body["Base Color"], t.mix(t.step(grain, 0.35, 0.65), (0.09, 0.045, 0.02, 1), (0.3, 0.17, 0.08, 1)))
    t.put(body["Roughness"], 0.75)
    t.put(body["Normal"], t.node("ShaderNodeBump", {"Height": grain, "Strength": 0.6}).outputs[0])
    return mat


def twig(ctx, mm, wide):
    """A stick that stands on its tip, which is its own middle."""
    points, faces, rings, round_ = [], [], 24, 14
    for k in range(rings + 1):
        up = k / rings
        size = wide / 2 * mm * min(0.45 + 6 * up, 1.0) * (1 + 0.25 * up)
        for j in range(round_):
            turn = math.tau * j / round_
            rough = 1 + 0.12 * noise.noise((3 * math.cos(turn), 3 * math.sin(turn), 14 * up))
            bow = 6 * mm * math.sin(5 * up)
            points.append((size * rough * math.cos(turn) + bow, size * rough * math.sin(turn), 480 * mm * up))
        if k:
            first = (k - 1) * round_
            for j in range(round_):
                n = (j + 1) % round_
                faces.append((first + j, first + n, first + round_ + n, first + round_ + j))
    faces += [tuple(range(round_ - 1, -1, -1)), tuple(range(rings * round_, (rings + 1) * round_))]
    mesh = bpy.data.meshes.new("棍子")
    mesh.from_pydata(points, [], faces)
    mesh.shade_smooth()
    mesh.materials.append(_wood())
    obj = bpy.data.objects.new("棍子", mesh)
    ctx.scene.collection.objects.link(obj)
    return obj


def _write(ctx, v):
    mm = real_size.mm(ctx, 1.0)
    font = None
    if v["font"].strip():
        font = bpy.data.fonts.load(v["font"].strip(), check_existing=True)
    lines = strokes.write(v["text"], font)
    if not lines:
        raise ValueError("没有字可写")
    size = v["size"] * mm
    lines = [k * size for k in lines]
    every = np.concatenate(lines)
    middle = (every.min(axis=0) + every.max(axis=0)) / 2
    turn = math.radians(v["turn"])
    spin = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    lines = [(k - middle) @ spin.T + _place(v["at"]) for k in lines]
    stick = bpy.data.objects.get(v["stick"].strip()) if v["stick"].strip() else None
    if v["stick"].strip() and stick is None:
        raise ValueError(f"没有叫 {v['stick']} 的物体")
    if stick is None:
        stick = bpy.data.objects.get("棍子") or twig(ctx, mm, v["wide"])
        lean = Matrix.Rotation(math.radians(24), 3, Vector((-0.45, -1, 0)).normalized())
        stick.rotation_mode, stick.rotation_quaternion = "QUATERNION", lean.to_quaternion()
    fps = ctx.scene.render.fps / ctx.scene.render.fps_base
    way = strokes.spread(lines, v["speed"] * mm / fps, (v["deep"] + 45) * mm)
    # What touches is the lowest place of the stick, wherever its middle is.
    ctx.view_layer.update()
    turned = stick.matrix_world.to_3x3()
    tip = min((turned @ p.co for p in stick.data.vertices), key=lambda p: p.z)
    top, start = v["ground"] + v["high"] * mm, v["start"]
    if stick.animation_data and stick.animation_data.action:
        stick.animation_data.action = None
    first, last = way[0], way[-1]
    air = (v["deep"] + 90) * mm
    way = [(first[0], first[1], air * (1 - k / 5)) for k in range(5)] + way
    way += [(last[0], last[1], air * k / 5) for k in range(1, 6)]
    for k, (x, y, up) in enumerate(way):
        stick.location = Vector((x, y, top - v["deep"] * mm + up)) - tip
        stick.keyframe_insert("location", frame=start + k)
    end = start + len(way) - 1
    ctx.scene.frame_end = max(ctx.scene.frame_end, end)
    said = f"{stick.name} 从第 {start} 帧写到第 {end} 帧；接着用 lookdev.snow_field 把它算进雪里"
    return Result(True, said, {"stick": stick.name, "end": end})


_GROUND = (
    Param("ground", "float", "地面多高，场景单位", default=0.0),
    Param("high", "float", "雪有多厚，毫米；酸奶有 8 就够", default=60.0, min=1.0, max=5000.0),
)
REGISTRY.add(
    Operation(
        id="lookdev.snow_field",
        label="雪地",
        description="一片会留痕迹的雪：脚踩出脚印，棍子划出字，边上堆起来，雪块溅出去又落下，碰过雪的东西沾上雪。"
        "照物体的动画算一遍，之后时间轴随便拖；物体不动就按现在的姿势压一次",
        params=(
            Param("objects", "str", "哪些东西会压到雪，逗号分隔；留空为选中的", default=""),
            *_GROUND,
            Param("wide", "float", "雪地左右多宽，毫米；0 按踩到的范围自己定", default=0.0, min=0.0, max=1e6),
            Param("long", "float", "雪地前后多长，毫米；0 同上", default=0.0, min=0.0, max=1e6),
            Param("at", "str", "定了宽和长时，雪地中心在哪个物体下面；留空为原点", default=""),
            Param(
                "patch",
                "bool",
                "只有这么一片雪，四周是干地面；要先定 wide 和 long，地面自己放一个平面",
                default=False,
            ),
            Param(
                "stuff",
                "enum",
                "地上是什么：雪，或者洒了一摊酸奶、蜂蜜；洒的东西配 patch 用",
                default=SNOW,
                choices=(SNOW, *goo.KINDS),
            ),
            Param("fine", "float", "一格多少毫米，越小越细越慢", default=4.0, min=0.2, max=1000.0),
            Param("rim", "float", "边上堆起来几分", default=1.0, min=0.0, max=4.0),
            Param("crumbs", "float", "溅出来的雪块几分；0 没有，酸奶不溅", default=1.0, min=0.0, max=10.0),
            Param(
                "stick",
                "float",
                "碰过的东西沾多少；0 不沾。踩酸奶时穿着袜子就沾在袜子上，脱掉时一起走",
                default=1.0,
                min=0.0,
                max=5.0,
            ),
            Param(
                "melt",
                "float",
                "沾的雪多少秒化完，照 2 毫米大的一粒算；水弄湿丝袜，往下渗。0 不化",
                default=0.0,
                min=0.0,
                max=1e5,
            ),
            Param("falling", "int", "天上飘多少片雪花；0 不飘", default=0, min=0, max=100000),
            Param("drawn", "bool", "赛璐璐画法：平涂两阶", default=False),
            *thick._REST,
        ),
        run=_run,
    )
)
REGISTRY.add(
    Operation(
        id="lookdev.snow_write",
        label="棍子写字",
        description="让一根棍子把字一笔一笔写出来，中文、英文都行。只管棍子的动画，再用雪地把它算进雪里",
        params=(
            Param("text", "str", "写什么", default="雪"),
            Param("size", "float", "一个字多高，毫米", default=220.0, min=1.0, max=1e6),
            Param("at", "str", "字的中间在哪个物体下面；留空为原点", default=""),
            Param("turn", "float", "字转多少度", default=0.0, min=-360.0, max=360.0),
            *_GROUND,
            Param("deep", "float", "插进雪里多深，毫米", default=30.0, min=0.0, max=5000.0),
            Param("stick", "str", "用哪个物体当棍子；留空自己做一根", default=""),
            Param("wide", "float", "自己做的棍子多粗，毫米", default=14.0, min=1.0, max=1000.0),
            Param("speed", "float", "一秒写多长，毫米", default=450.0, min=1.0, max=1e6),
            Param("start", "int", "从第几帧开始", default=1, min=-100000, max=1000000),
            Param("font", "str", "字体文件；留空用 Blender 自带的", default=""),
        ),
        run=_write,
    )
)
