# SPDX-License-Identifier: GPL-3.0-only
"""Thick stuff on a surface: heaps of foam, and yogurt, honey or slime that runs down.

It is made of grains. Each knows the triangle it sits on and how high over it, so the stuff goes with
whatever the thing underneath does; geometry nodes melt the grains into one body. How much there is, or
how far it has run, is one number that can be keyed. Nothing is simulated: paths follow the slope found at
the start.
"""

import math
import random

import bpy
import numpy as np
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, slab, soak, stuff, toon_nodes, toon_ops

GROUP, SKIN, VERSION = "MRelay 堆料", "MRelay 泡纹", 3
MARK, HOW_MUCH = "mrelay_thick", "多少"
FOAMS = {  # highest and widest heap, the largest loose bubble: mm
    "沐浴泡沫": (16.0, 45.0, 4.0),
    "绵密泡沫": (12.0, 40.0, 1.6),
    "大泡泡": (14.0, 45.0, 9.0),
}
POURS = {  # slab, body of a run, its head, how far it runs, how far the pool spreads: mm
    "酸奶": ("酸奶", 3.2, 4.6, 70.0, 22.0),
    "希腊酸奶": ("希腊酸奶", 4.0, 5.4, 34.0, 20.0),
    "稀酸奶": ("稀酸奶", 2.2, 3.4, 105.0, 26.0),
    "蜂蜜": ("蜂蜜", 2.2, 4.2, 110.0, 18.0),
    "粘液": ("粘液", 2.6, 5.0, 90.0, 24.0),
    "巧克力酱": ("巧克力酱", 2.4, 3.8, 80.0, 24.0),
}


def seat(t, thing, side=""):
    """(where the triangle of each point is now, which way it faces), for points that keep v0-v2 and w0-w2;
    side goes before those names where a point is tied to two things."""

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    below = t.node("GeometryNodeObjectInfo", {0: thing}, transform_space="RELATIVE").outputs["Geometry"]
    where = normal = None
    for k in range(3):
        share = own(f"{side}w{k}")
        for of, now in (("GeometryNodeInputPosition", where), ("GeometryNodeInputNormal", normal)):
            read = {"Geometry": below, "Value": t.node(of).outputs[0], "Index": own(f"{side}v{k}", "INT")}
            node = t.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
            for key, value in read.items():
                t.put(next(s for s in node.inputs if s.name == key and s.enabled), value)
            part = t.vec("SCALE", next(s for s in node.outputs if s.enabled), share)
            both = part if now is None else t.vec("ADD", now, part)
            where, normal = (both, normal) if of.endswith("Position") else (where, both)
    return where, normal


def grains_group():
    """Puts the grains where their triangle is now, melts them together, strews loose bubbles on top."""
    group, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Geometry", "NodeSocketGeometry")
    socket(group, "底下", "NodeSocketObject")
    socket(group, HOW_MUCH, "NodeSocketFloat", default=1.0, low=0.0, high=1.0)
    for name in ("细", "头"):
        socket(group, name, "NodeSocketFloat", default=0.001, low=0.0, high=1e6)
    for name in ("料", "泡"):
        socket(group, name, "NodeSocketMaterial")
    socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    where, normal = seat(t, i["底下"])
    # A run has a head that is thicker than the rest; behind it lies what it left. A heap just swells.
    s, long, loose = own("s"), own("long"), own("loose")
    front = m("MULTIPLY", i[HOW_MUCH], long)
    back = m("SUBTRACT", front, s)
    out = m("GREATER_THAN", m("ADD", back, m("MULTIPLY", i["头"], 0.001)), 0.0)
    head = m("DIVIDE", m("SUBTRACT", back, i["头"]), m("MAXIMUM", i["头"], 1e-9))
    head = m("EXPONENT", m("MULTIPLY", m("MULTIPLY", head, head), -0.7))
    swell = m("MULTIPLY_ADD", m("MULTIPLY", head, own("runs")), 0.6, 1.0)
    grown = t.step(back, 0.0, i["头"])
    size = m("MULTIPLY", m("MULTIPLY", own("radius"), swell), m("MULTIPLY", out, grown))
    lift = m("MULTIPLY", own("lift"), m("MULTIPLY", swell, grown))
    place = vec(
        "ADD", vec("ADD", where, vec("SCALE", vec("NORMALIZE", normal), lift)), own("fall", "FLOAT_VECTOR")
    )
    points = t.node("GeometryNodeMeshToPoints", {"Mesh": i["Geometry"], "Position": place, "Radius": size})
    points = t.node(
        "GeometryNodeDeleteGeometry",
        {0: points.outputs[0], 1: m("LESS_THAN", size, m("MULTIPLY", i["细"], 0.3))},
        domain="POINT",
    ).outputs[0]
    apart = t.node("GeometryNodeSeparateGeometry", {0: points, 1: loose}, domain="POINT").outputs
    radius = t.node("GeometryNodeInputRadius").outputs[0]
    body = t.node("GeometryNodePointsToVolume", {"Points": apart[1], "Radius": radius, "Voxel Size": i["细"]})
    for node_socket in body.inputs:
        if node_socket.name == "Resolution Mode":
            node_socket.default_value = "Size"
    body = t.node("GeometryNodeVolumeToMesh", {"Volume": body.outputs[0], "Threshold": 0.1}).outputs[0]
    smooth = t.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    t.put(next(s for s in smooth.inputs if s.enabled), t.node("GeometryNodeInputPosition").outputs[0])
    smooth.inputs["Iterations"].default_value = 6
    smoothed = next(s for s in smooth.outputs if s.enabled)
    body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Position": smoothed}).outputs[0]
    below = t.node("GeometryNodeObjectInfo", {0: i["底下"]}, transform_space="RELATIVE").outputs["Geometry"]
    body = stuff.streaked(t, stuff.measured(t, body, below), apart[1])
    body = t.node("GeometryNodeSetMaterial", {"Geometry": body, "Material": i["料"]}).outputs[0]
    ball = t.node("GeometryNodeMeshIcoSphere", {"Radius": 1.0, "Subdivisions": 4}).outputs[0]
    ball = t.node("GeometryNodeSetShadeSmooth", {0: ball}).outputs[0]
    ball = t.node("GeometryNodeSetMaterial", {"Geometry": ball, "Material": i["泡"]}).outputs[0]
    balls = t.node("GeometryNodeInstanceOnPoints", {"Points": apart[0], "Instance": ball, "Scale": radius})
    balls = balls.outputs[0]
    body = t.node("GeometryNodeSetShadeSmooth", {0: body}).outputs[0]
    both = t.node("GeometryNodeJoinGeometry")
    group.links.new(balls, both.inputs[0])
    group.links.new(body, both.inputs[0])
    t.node("NodeGroupOutput", {0: both.outputs[0]})
    return group


class _Ground:
    """The surface as it stands now, in the world."""

    def __init__(self, ctx, obj):
        shown = obj.evaluated_get(ctx.evaluated_depsgraph_get())
        mesh, world = shown.data, obj.matrix_world
        if len(mesh.vertices) == 0:
            raise ValueError(f"{obj.name} 没有面，料没处放")
        mesh.calc_loop_triangles()
        self.points = [world @ v.co for v in mesh.vertices]
        self.tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        self.tree = BVHTree.FromPolygons(self.points, self.tris)
        turn = world.to_3x3().inverted_safe().transposed()
        self.normals = [(turn @ v.normal).normalized() for v in mesh.vertices]

    def at(self, spot, reach=1e9):
        """(the nearest place, the way out, its triangle)"""
        place, _, tri, _ = self.tree.find_nearest(spot, reach)
        if place is None:
            return None
        w = self.weights(place, tri)
        out = sum((self.normals[v] * k for v, k in zip(self.tris[tri], w, strict=True)), Vector())
        return place, out.normalized(), tri

    def weights(self, place, tri):
        a, b, c = (self.points[v] for v in self.tris[tri])
        whole = (b - a).cross(c - a)
        size = whole.length_squared or 1e-30
        u = (c - b).cross(place - b).dot(whole) / size
        v = (a - c).cross(place - c).dot(whole) / size
        return u, v, 1 - u - v


class _Grains:
    def __init__(self, ground):
        self.ground, self.rows = ground, []

    def add(
        self,
        hit,
        radius,
        lift,
        s=0.0,
        long=1.0,
        runs=0.0,
        loose=False,
        fall=(0, 0, 0),
        flow=(0, 0, 0),
        run=0.0,
    ):
        place, out, tri = hit
        self.rows.append(
            (
                *self.ground.tris[tri],
                *self.ground.weights(place, tri),
                radius,
                lift,
                s,
                long,
                runs,
                loose,
                *fall,
                *flow,
                *out,
                run,
            )
        )

    def object(self, name, ctx):
        data, mesh = np.array(self.rows), bpy.data.meshes.new(name)
        mesh.vertices.add(len(data))
        for k in range(3):
            mesh.attributes.new(f"v{k}", "INT", "POINT").data.foreach_set(
                "value", data[:, k].astype(np.int32)
            )
        names = ("w0", "w1", "w2", "radius", "lift", "s", "long", "runs", "loose")
        for k, key in enumerate(names):
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", data[:, 3 + k])
        fall = mesh.attributes.new("fall", "FLOAT_VECTOR", "POINT").data
        fall.foreach_set("vector", data[:, 12:15].ravel())
        for k, key in ((15, "flow"), (18, "out")):
            mesh.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set(
                "vector", data[:, k : k + 3].ravel()
            )
        mesh.attributes.new("run", "FLOAT", "POINT").data.foreach_set("value", data[:, 21])
        obj = bpy.data.objects.new(name, mesh)
        ctx.scene.collection.objects.link(obj)
        return obj


def heap(ground, grains, centre, high, wide, bubble, mm, dice):
    """One heap of foam round a place: a lumpy body, and bubbles that stand out of it."""
    middle, out, _ = ground.at(centre)
    side = Vector((0, 0, 1)).cross(out)
    steep = min(side.length, 1.0)  # on the flat it does not slide
    side = side.normalized() if steep > 0.1 else out.orthogonal().normalized()
    down = side.cross(out)
    down *= -1 if down.z > 0 else 1
    shift = Vector([dice.uniform(-50, 50) for _ in range(3)])

    def somewhere():
        """A place, and how high the foam is there: a heap that has slid, thin at its tail, and scraps."""
        far, turn = 1.9 * wide * math.sqrt(dice.random()), dice.uniform(0, math.tau)
        x, y = far * math.cos(turn) / wide, far * math.sin(turn) / wide
        hit = ground.at(middle + side * (x * wide) + down * (y * wide), wide)
        if hit is None or hit[1].dot(out) < -0.2:
            return None, 0.0
        big, small = (noise.noise(hit[0] / (k * wide) + shift) for k in (0.45, 0.13))
        slid = y / (1 + 0.9 * steep) if y > 0 else y * 1.25
        narrow = 1 + 0.5 * steep * max(y, 0)
        edge = 1 - 1.35 * ((x * narrow) ** 2 + slid**2) + 0.95 * big + 0.4 * small
        scrap = 0.05 if small > 0.42 and far < 1.7 * wide else 0.0
        return hit, high * max(min(edge, 1.3) * 0.85, scrap, 0.0) ** 0.85

    grain = 2.3 * mm
    for _ in range(int(min(60.0 * (wide / grain) ** 2, 40000))):
        hit, top = somewhere()
        if hit and top > 0.25 * grain:
            grains.add(
                hit,
                grain * dice.uniform(0.8, 1.35) * min(1.0, 0.45 + 0.25 * top / grain),
                top * dice.random() ** 0.6,
            )
    for _ in range(int(min(5.0 * (wide / mm) ** 2, 20000))):
        hit, top = somewhere()
        if hit and top > 0.25 * grain:
            size = max(0.5 * bubble * dice.random() ** 3.5, dice.uniform(0.35, 0.8) * mm)  # few are large
            grains.add(hit, size, top + grain * 0.72 + size * dice.uniform(0.1, 0.6), loose=True)


def run_down(ground, start, step, long):
    """[(place on the surface or where it hangs, how far it hangs)] as something heavy slides down."""
    path, hit = [], ground.at(start)
    speed = Vector((0, 0, -1))
    done = 0.0
    while done < long:
        place, out, _ = hit
        down = Vector((0, 0, -1))
        down -= out * down.dot(out)
        if out.z < -0.55 or down.length < 0.06:  # under a ledge it lets go; on the flat it stays
            hangs = out.z < -0.5
            path.append((hit, 0.0))
            for k in range(1, int((long - done) / step) if hangs else 0):
                path.append((hit, k * step))
            break
        path.append((hit, 0.0))
        speed = (speed * 0.6 + down.normalized() * 0.4).normalized()
        nearer = ground.at(place + speed * step, 4 * step)
        if nearer is None or (nearer[0] - place).length < 0.2 * step:
            break
        hit, done = nearer, done + step
    return path


def pour(ground, grains, centre, how, runs, mm, dice):
    """A pool round a place and runs out of it, each with its own length."""
    _, body, head, far, wide = how
    body, head, far, wide = body * mm, head * mm, far * mm, wide * mm
    middle, out, _ = ground.at(centre)
    side = Vector((0, 0, 1)).cross(out)
    side = side.normalized() if side.length > 0.1 else out.orthogonal().normalized()
    other, step = out.cross(side), 0.45 * body
    shift = Vector([dice.uniform(-50, 50) for _ in range(3)])
    for _ in range(int(5 * (wide / step) ** 2)):
        r, turn = wide * math.sqrt(dice.random()), dice.uniform(0, math.tau)
        hit = ground.at(middle + side * (r * math.cos(turn)) + other * (0.7 * r * math.sin(turn)), wide)
        lump = 0.3 * noise.noise(Vector((math.cos(turn), math.sin(turn), 0)) * 1.4 + shift)
        if hit and r < wide * (0.8 + lump):
            # It is there from the start: behind every head.
            grains.add(hit, body * dice.uniform(0.85, 1.1), 0.25 * body, s=0.0, long=max(far, 1.5 * head))
    # Where the runs leave the pool. They are not alike: a few are heavy and go far, most stop soon.
    leave = sorted(dice.uniform(-0.85, 0.85) * wide for _ in range(runs))
    kept = [(x, dice.random()) for k, x in enumerate(leave) if not k or x - leave[k - 1] > 1.5 * body]
    kept = [(x, far * (0.22 + 0.78 * luck**1.6), 0.65 + 0.75 * luck) for x, luck in kept]

    def slide(x, long, thick, runs):
        low = 0.7 * math.sqrt(max(wide * wide * 0.6 - x * x, 0.0))
        path = run_down(ground, middle + side * x + other * low * _down(other), step, long)
        for n, (hit, hang) in enumerate(path):
            before, after = path[max(n - 1, 0)], path[min(n + 1, len(path) - 1)]
            flow = after[0][0] - before[0][0] + Vector((0, 0, before[1] - after[1]))
            flow = flow.normalized() if runs else Vector()  # only what runs by itself is drawn out in lines
            wave = 1 + 0.2 * noise.noise(Vector((n * 0.09, x / wide * 9, 0)) + shift)
            thin = 1 / (1 + hang / (3 * head)) if hang else 1.0
            size = body * thick * wave * thin
            grains.add(
                hit,
                size,
                0.3 * size,
                s=n * step,
                long=long,
                runs=runs,
                fall=(0, 0, -hang),
                flow=flow,
                run=n * step,
            )

    for x, long, thick in kept:
        slide(x, long, thick, 1.0)
    # Between them the pool sags in bows, deeper the nearer a run is.
    for k in range(int(2 * wide / step) if kept else 0):
        x = -wide + (k + 0.5) * step
        near, long, thick = min((abs(x - at), long, thick) for at, long, thick in kept)
        slide(x, 0.05 * far + 0.42 * long * math.exp(-near / (0.9 * body * thick)), 0.8, 0.0)


def coil(ground, grains, spot, body, wide, turns, dice):
    """The stream lays itself down in rings, each on the one before, and ends in a tip."""
    middle, out, _ = ground.at(spot)
    side = out.orthogonal().normalized()
    other, start = out.cross(side), dice.uniform(0, math.tau)
    steps, gone = max(int(turns * 60), 2), 0.0
    for k in range(steps):
        x = k / steps
        far = 0.62 * wide * (1 - x) ** 0.8 * (1 + 0.06 * math.sin(9 * x + start))
        turn = start + math.tau * turns * x
        hit = ground.at(middle + side * far * math.cos(turn) + other * far * math.sin(turn))
        lift = body * (0.9 + 1.25 * turns * x)
        flow = other * math.cos(turn) - side * math.sin(turn)
        grains.add(hit, body * (1.0 - 0.55 * x**6), lift, 0.0, flow=flow, run=gone)
        gone += math.tau * turns / steps * far


def drip(ground, grains, spot, body, wide, dice):
    """One drop that splashed off to the side: most fall near and are small; the larger have run a bit."""
    middle, out, _ = ground.at(spot)
    side = out.orthogonal().normalized()
    turn, far = dice.uniform(0, math.tau), wide * (1.15 + 2.2 * dice.random() ** 1.8)
    hit = ground.at(middle + (side * math.cos(turn) + out.cross(side) * math.sin(turn)) * far, wide)
    if hit is None:
        return
    size = body * (0.38 + 0.5 * dice.random() ** 2.5)
    path = run_down(
        ground, hit[0], 0.5 * size, size * dice.uniform(0.5, 9) if size > 0.55 * body else 0.6 * size
    )
    for k, (place, hang) in enumerate(path):
        share = (k + 1) / len(path)
        grains.add(place, size * (0.55 + 0.45 * share), 0.45 * size, fall=(0, 0, -hang))


def _down(other):
    """Which way along the pool's second side is down."""
    return 1.0 if other.z < 0 else -1.0


def _foam_material(ctx, mm):
    mat = slab.build(ctx, [(None, ["泡沫"])], [], color=None)
    mat.name = "泡沫"
    tree = mat.node_tree
    t = toon_nodes._Tree(tree)
    place = t.vec("SCALE", t.node("ShaderNodeNewGeometry").outputs["Position"], 1 / mm)
    # It is all bubbles: caps of three sizes, and shade where they meet.
    tall, shade = 0.0, 1.0
    for size, deep in ((3.2, 0.5), (1.5, 0.5), (0.7, 0.35)):
        cell = t.node("ShaderNodeTexVoronoi", {"Vector": place, "Scale": 1 / size}).outputs["Distance"]
        off = t.math("DIVIDE", cell, 0.75)
        cap = t.math("SQRT", t.math("MAXIMUM", t.math("SUBTRACT", 1.0, t.math("MULTIPLY", off, off)), 0.02))
        tall = t.math("MULTIPLY_ADD", cap, deep * size * 0.5, tall)
        shade = t.math("MULTIPLY", shade, t.math("MULTIPLY_ADD", t.step(cap, 0.1, 0.75), 0.09, 0.91))
    bump = t.node("ShaderNodeBump", {"Height": t.math("MULTIPLY", tall, mm), "Distance": 1.0}).outputs[0]
    body = next(n for n in tree.nodes if n.type == "GROUP")
    t.put(body.inputs["Normal"], bump)
    paint = tuple(body.inputs["Base Color"].default_value)[:3]
    t.put(body.inputs["Base Color"], t.vec("SCALE", paint, shade))
    return mat


def _bubble_material():
    """A film of soap round nothing: it shines, most at the rim, in the colours of its thickness."""
    mat = bpy.data.materials.new("肥皂泡")
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    m = t.math
    geo = t.node("ShaderNodeNewGeometry").outputs
    face = m("ABSOLUTE", t.vec("DOT_PRODUCT", geo["Normal"], geo["Incoming"]))
    rim = m("MULTIPLY_ADD", m("POWER", m("SUBTRACT", 1.0, face), 3.0), 0.75, 0.04)
    wide = t.node("ShaderNodeTexNoise", {"Vector": geo["Position"], "Scale": 160.0}).outputs[0]
    # Twice through the film: a colour comes back strong where its waves fall together.
    way = m("MULTIPLY", m("MULTIPLY_ADD", wide, 700.0, 150.0), m("SQRT", m("MULTIPLY_ADD", face, 0.44, 0.56)))
    parts = {}
    for k, wave in enumerate((620.0, 540.0, 460.0)):
        turn = m("MULTIPLY", way, 2 * 1.33 * math.tau / wave)
        parts[k] = m("MULTIPLY_ADD", m("COSINE", turn), -0.42, 0.62)
    color = t.node("ShaderNodeCombineColor", parts).outputs[0]
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Color": color, "Roughness": 0.04}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    t.node(
        "ShaderNodeOutputMaterial",
        {0: t.node("ShaderNodeMixShader", {0: rim, 1: clear, 2: shine}).outputs[0]},
    )
    mat.surface_render_method, mat.use_transparent_shadow = "BLENDED", True
    return mat


def _spots(ctx, v, ground, dice):
    names = [n.strip() for n in v["at"].replace("，", ",").split(",") if n.strip()]
    if missing := [n for n in names if n not in bpy.data.objects]:
        raise ValueError(f"没有这些物体：{'、'.join(missing)}")
    if names:
        return [bpy.data.objects[n].matrix_world.translation.copy() for n in names]
    faces = [t for t in ground.tris if sum(ground.normals[k].z for k in t) > -0.6]
    if not faces:
        raise ValueError("没有朝上或竖着的面，料放不住")
    return [sum((ground.points[k] for k in dice.choice(faces)), Vector()) / 3 for _ in range(v["count"])]


def _clear(obj, mark=MARK):
    gone = [o for o in bpy.data.objects if o.get(mark) == obj.name]
    for old in gone:
        mesh, mats = old.data, [s for s in old.data.materials if s]
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(mesh)
        for mat in mats:
            if not mat.users:
                bpy.data.materials.remove(mat)
    return len(gone)


def finish(ctx, obj, made, tree, given, mats, mark=MARK):
    """Hangs the nodes on what was made and ties it to the thing it lies on."""
    made[mark] = obj.name
    for mat in mats:
        made.data.materials.append(mat)
    mod = made.modifiers.new("堆料", "NODES")
    mod.node_group = tree
    for item in tree.interface.items_tree:
        if item.in_out == "INPUT" and given.get(item.name) is not None:
            # Read anew each time: Blender may drop what an older look at the inputs pointed to.
            getattr(mod.properties.inputs, item.identifier).value = given[item.name]
    made.update_tag()
    ctx.view_layer.update()
    return made


def _finish(ctx, obj, grains, name, fine, head, mat, bubbles, much):
    given = {"底下": obj, HOW_MUCH: much, "细": fine, "头": head, "料": mat, "泡": bubbles}
    mats = [k for k in (mat, bubbles) if k]
    return finish(ctx, obj, grains.object(name, ctx), grains_group(), given, mats)


def _start(ctx, v):
    ctx.view_layer.update()
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    if v["remove"]:
        done = sum(_clear(o) for o in objects)
        for obj in objects:
            soak.dry(obj)
        return objects, Result(True, f"清掉了 {done} 处", {"removed": done})
    return objects, None


def cover(ground, grains, high, bubble, mm, dice):
    """Foam over the whole of a thing, in swells: nothing of it shows. Returns how finely to melt it."""
    corners = [[ground.points[v] for v in t] for t in ground.tris]
    areas = np.cumsum([(b - a).cross(c - a).length / 2 for a, b, c in corners])
    shift = Vector([dice.uniform(-50, 50) for _ in range(3)])
    # A large thing gets larger grains, or there would be millions.
    grain = max(2.3 * mm, math.sqrt(2.2 * areas[-1] / 45000))

    def somewhere():
        tri = int(np.searchsorted(areas, dice.random() * areas[-1]))
        u, v = dice.random(), dice.random()
        u, v = (1 - u, 1 - v) if u + v > 1 else (u, v)
        a, b, c = corners[tri]
        hit = ground.at(a * (1 - u - v) + b * u + c * v)
        swell = noise.noise(hit[0] / (2.2 * high) + shift) + 0.4 * noise.noise(hit[0] / (0.7 * high) + shift)
        return hit, high * min(max(0.55 + 0.75 * swell, 0.12), 1.2)

    for _ in range(int(min(6 * areas[-1] / grain**2, 45000))):
        hit, top = somewhere()
        lift = top * dice.random() ** 0.6
        grains.add(hit, grain * dice.uniform(0.75, 1.3), lift, 0.5 * lift / high * mm)
    for _ in range(int(min(0.9 * areas[-1] / mm**2 / 6, 14000))):
        hit, top = somewhere()
        size = 0.5 * bubble * dice.random() ** 3.5 + dice.uniform(0.35, 0.8) * mm
        grains.add(hit, size, top + size * dice.uniform(0.1, 0.6), 0.6 * mm, loose=True)
    return max(0.6 * mm, 0.3 * grain)


def _foam(ctx, v):
    objects, over = _start(ctx, v)
    if over:
        return over
    mm, dice, made = real_size.mm(ctx, 1.0), random.Random(v["seed"]), []
    high, wide, bubble = FOAMS[v["preset"]]
    high, wide = v["high"] or high, v["wide"] or wide
    froth, bubbles = _foam_material(ctx, mm), _bubble_material()
    for obj in objects:
        ground = _Ground(ctx, obj)
        grains = _Grains(ground)
        fine = 0.6 * mm
        if v["whole"]:
            fine = cover(ground, grains, high * mm, bubble * mm, mm, dice)
        for spot in () if v["whole"] else _spots(ctx, v, ground, dice):
            heap(ground, grains, spot, high * mm, wide * mm, bubble * mm, mm, dice)
        if not grains.rows:
            raise ValueError(f"{obj.name} 上没有放得住泡沫的地方")
        made.append(_finish(ctx, obj, grains, f"泡沫·{obj.name}", fine, mm, froth, bubbles, v["amount"]).name)
    return Result(True, f"{'、'.join(made)}{real_size.note(ctx, objects)}", {"objects": made})


def _pour(ctx, v):
    objects, over = _start(ctx, v)
    if over:
        return over
    mm, dice, made = real_size.mm(ctx, 1.0), random.Random(v["seed"]), []
    name, body, head, far, wide = POURS[v["preset"]]
    how = (name, body, head, v["far"] or far, v["wide"] or wide)
    mat = stuff.of(ctx, name, v)
    whey = v["whey"] if v["whey"] >= 0 else stuff.KINDS[name][3]
    for obj in objects:
        ground = _Ground(ctx, obj)
        grains = _Grains(ground)
        for spot in _spots(ctx, v, ground, dice):
            pour(ground, grains, spot, how, v["runs"], mm, dice)
            if v["coil"]:
                coil(ground, grains, spot, body * mm, how[4] * mm, v["coil"], dice)
            for _ in range(v["drops"]):
                drip(ground, grains, spot, body * mm, how[4] * mm, dice)
            if whey:  # it runs ahead of the rest, thin
                thin = (name, 0.42 * body, 0.6 * head, how[3] * (1 + 0.5 * whey), how[4] * (1 + 0.35 * whey))
                pour(ground, grains, spot, thin, v["runs"], mm, dice)
        fine = (0.17 if whey else 0.25) * body * mm
        name = f"{v['preset']}·{obj.name}"
        done = _finish(ctx, obj, grains, name, fine, head * mm, mat, None, v["amount"])
        if v["soak"]:
            lies = [o for o in bpy.data.objects if o.get(MARK) == obj.name]  # what was poured before too
            soak.soak(ctx, obj, lies, v["soak"], 0.75 * body, mm)
        made.append(done.name)
    return Result(True, f"{'、'.join(made)}{real_size.note(ctx, objects)}", {"objects": made})


_WHERE = (
    Param("objects", "str", "放在哪些物体上，逗号分隔；留空为选中的", default=""),
    Param("at", "str", "放在哪：空物体的名字，逗号分隔；留空为随便挑", default=""),
    Param("count", "int", "随便挑几处", default=1, min=1, max=40),
)
_REST = (
    Param("seed", "int", "换一种样子", default=1, min=0, max=100000),
    Param("remove", "bool", "清掉", default=False),
)
REGISTRY.add(
    Operation(
        id="lookdev.foam",
        label="泡沫",
        description="洗澡的泡沫：一堆堆白沫，上面有大大小小的肥皂泡。物体动，泡沫跟着动；多少能打关键帧",
        params=(
            *_WHERE,
            Param("whole", "bool", "整个变成泡沫，不是一堆一堆的", default=False),
            Param("preset", "enum", "哪种泡沫", default="沐浴泡沫", choices=tuple(FOAMS)),
            Param("high", "float", "堆多高，毫米；0 按这种泡沫自己的", default=0.0, min=0.0, max=10000.0),
            Param("wide", "float", "一堆的半径，毫米；0 按这种泡沫自己的", default=0.0, min=0.0, max=10000.0),
            Param("amount", "float", "多少，0 没有，1 全有", default=1.0, min=0.0, max=1.0),
            *_REST,
        ),
        run=_foam,
    )
)
REGISTRY.add(
    Operation(
        id="lookdev.pour",
        label="浇上去",
        description="酸奶、蜂蜜、粘液、巧克力酱：浇上一摊，颜色、混浊、乳清、奶块都能调，薄的地方透；沿着表面往下淌，头上一滴最厚。淌多远能打关键帧",
        params=(
            *_WHERE,
            Param("preset", "enum", "浇什么", default="酸奶", choices=tuple(POURS)),
            Param("runs", "int", "淌几道", default=6, min=0, max=60),
            Param("far", "float", "最远淌多远，毫米；0 按它自己的", default=0.0, min=0.0, max=100000.0),
            Param("wide", "float", "那一摊的半径，毫米；0 按它自己的", default=0.0, min=0.0, max=10000.0),
            Param("drops", "int", "旁边溅开几滴", default=0, min=0, max=200),
            Param("soak", "float", "底下是布时湿痕洇开多宽，毫米；0 不洇", default=0.0, min=0.0, max=1000.0),
            Param("coil", "float", "上面盘着堆几圈，像刚挤上去", default=0.0, min=0.0, max=8.0),
            *stuff.params(Param),
            Param("amount", "float", "淌到哪了，0 刚浇上，1 淌到头", default=1.0, min=0.0, max=1.0),
            *_REST,
        ),
        run=_pour,
    )
)
