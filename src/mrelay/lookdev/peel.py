# SPDX-License-Identifier: GPL-3.0-only
"""Takes a stocking off: a hand turns the cuff down the leg, over the heel, off the toes, and lets it fall.

Between the toes and the top a harmonic field is laid over the cloth. It has no peaks of its own, not at
the heel either, so whoever walks down it from anywhere arrives at the toes: these are the ways the hand goes.
Only the cuff is led along them; the rest is cloth, kept from going through itself and through the leg by
the solver in rust/crates/geom/src/cloth.rs. The leg it slides on is the stocking as it was worn: closed over
the gaps between the toes, and moving with the leg.

It is worked out once along the animation and kept as a table, so the timeline can be dragged freely.
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

from ..agent import rust_host
from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, stocking, toon_nodes, toon_ops

GROUP, VERSION, MARK = "MRelay 脱袜子", 1, "mrelay_peel"
NAME, MOVED = "脱袜子", "moved"
CAP = 14.0  # mm at the toes that stay together as the end of the sock
LEVEL = 9.0  # mm between the noted places on a way down
GAP = 0.35  # mm: with the 0.7 of cloth.rs it slides this much higher than it was worn, so toes stay under it
GRIP, STICK = 0.3, 0.03  # see Knit in cloth.rs
OPEN = 0.85  # the hand never closes the cuff further than this
THICK = 2.0  # how far layers stay apart, in edges of the net
OVER = 0.57  # share of the time until the cuff is past the toes
FOOT = 55.0  # mm from the toes where the cuff leaves the foot and goes straight on


def group():
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "表", "NodeSocketObject")
    for name in ("点数", "从", "到"):
        socket(tree, name, "NodeSocketInt")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math
    table = t.node("GeometryNodeObjectInfo", {0: i["表"]}, transform_space="RELATIVE").outputs["Geometry"]
    frame = m(
        "MINIMUM", m("MAXIMUM", t.node("GeometryNodeInputSceneTime").outputs["Frame"], i["从"]), i["到"]
    )
    row = m("SUBTRACT", frame, i["从"])
    low = m("FLOOR", row)
    high = m("MINIMUM", m("ADD", low, 1.0), m("SUBTRACT", i["到"], i["从"]))

    def read(row, what, kind):
        at = m("MULTIPLY_ADD", row, i["点数"], t.node("GeometryNodeInputIndex").outputs[0])
        node = t.node("GeometryNodeSampleIndex", data_type=kind, domain="POINT")
        for key, value in {"Geometry": table, "Value": what, "Index": at}.items():
            t.put(next(s for s in node.inputs if s.name == key and s.enabled), value)
        return next(s for s in node.outputs if s.enabled)

    here = t.node("GeometryNodeInputPosition").outputs[0]
    own = t.node("GeometryNodeInputNamedAttribute", {0: MOVED}, data_type="FLOAT").outputs[0]
    part = m("SUBTRACT", row, low)
    place = t.either(part, *(read(k, here, "FLOAT_VECTOR") for k in (low, high)))
    moved = [read(k, own, "FLOAT") for k in (low, high)]
    moved = m("MULTIPLY_ADD", m("SUBTRACT", moved[1], moved[0]), part, moved[0])
    body = t.node(
        "GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Position": t.either(moved, here, place)}
    ).outputs[0]
    soft = t.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    t.put(next(s for s in soft.inputs if s.enabled), t.node("GeometryNodeInputNormal").outputs[0])
    soft.inputs["Iterations"].default_value = 1
    soft = t.vec("NORMALIZE", next(s for s in soft.outputs if s.enabled))
    done = t.node(
        "GeometryNodeSetMeshNormal", {"Mesh": body, "Custom Normal": soft}, mode="FREE", domain="POINT"
    ).outputs[0]
    # Where nothing has moved the stocking keeps the light it had.
    still = t.node("GeometryNodeAttributeStatistic", {"Geometry": body, "Attribute": moved}).outputs["Max"]
    out = t.node("GeometryNodeSwitch", input_type="GEOMETRY")
    for key, value in (
        ("Switch", m("GREATER_THAN", still, 0.0)),
        ("False", i["Geometry"]),
        ("True", done),
    ):
        t.put(out.inputs[key], value)
    t.node("NodeGroupOutput", {0: out.outputs[0]})
    return tree


def _loops(edges, count):
    """The points of closed lines, in order."""
    near = [[] for _ in range(count)]
    for a, b in edges.tolist():
        near[a].append(b)
        near[b].append(a)
    left, out = set(range(count)), []
    while left:
        at = min(left)
        loop = []
        while at is not None:
            loop.append(at)
            left.discard(at)
            at = next((k for k in near[at] if k in left), None)
        out.append(np.array(loop))
    return out


class Net:
    """One sock as points and faces, lying as it was put on."""

    def __init__(self, points, faces):
        self.points, self.faces = points, faces
        sides = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)])
        sides.sort(axis=1)
        self.edges, count = np.unique(sides, axis=0, return_counts=True)
        self.rim, hem = np.unique(self.edges[count == 1], return_inverse=True)
        self.hem = hem.reshape(-1, 2)  # its edges, counted along the rim's own points
        self.loops = _loops(self.hem, len(self.rim))
        self.long = np.linalg.norm(points[self.edges[:, 0]] - points[self.edges[:, 1]], axis=1)
        self.tris = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        self.tree = BVHTree.FromPolygons(points.tolist(), self.tris.tolist())
        self.degree = np.bincount(self.edges.ravel(), minlength=len(points)).astype(float)

    def spaced(self, place, rounds=12):
        """The rim as a hand holds it: without corners, and its points as far apart as they were made."""
        place = place.copy()
        for loop in self.loops:
            here = place[loop]
            for _ in range(rounds):
                here = 0.5 * here + 0.25 * (np.roll(here, 1, axis=0) + np.roll(here, -1, axis=0))
            rest = self.points[self.rim[loop]]
            made, now = (
                np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(x, -1, axis=0) - x, axis=1))])
                for x in (rest, here)
            )
            want = made[:-1] / made[-1] * now[-1]
            # No point in going round: what counts is that on the whole they stay where they are.
            want = want + np.mean(now[:-1] - want)
            closed = np.concatenate([here, here[:1]])
            place[loop] = np.stack([np.interp(want % now[-1], now, closed[:, k]) for k in range(3)], axis=1)
        return place

    def spread(self, value):
        """The sum over the neighbours."""
        a, b = self.edges.T
        n = len(self.points)
        return np.bincount(a, value[b], n) + np.bincount(b, value[a], n)

    def walk(self, start):
        """How far each point is from the start along the edges."""
        far = np.full(len(self.points), np.inf)
        far[start] = 0
        a, b = self.edges.T
        while True:
            new = far.copy()
            np.minimum.at(new, a, far[b] + self.long)
            np.minimum.at(new, b, far[a] + self.long)
            if np.array_equal(new, far):
                return far
            far = new

    def field(self, low, high):
        """0 at low, 1 at high, and everywhere else the mean of the neighbours."""
        fixed = np.zeros(len(self.points), bool)
        fixed[low] = fixed[high] = True
        u = np.zeros(len(self.points))
        u[high] = 1
        free = ~fixed

        def pull(x):
            return np.where(free, self.degree * x - self.spread(x), 0)

        r = -pull(u)
        p, old = r / self.degree, None
        z = p.copy()
        old = r @ z
        first = old
        for _ in range(4000):
            q = pull(p)
            step = old / max(p @ q, 1e-300)
            u, r = u + step * p, r - step * q
            z = r / self.degree
            new = r @ z
            if new < 1e-14 * first:
                break
            p, old = z + new / old * p, new
        return u

    def even(self, points, worst):
        """Points that were left behind go back to between their neighbours."""
        a, b = self.edges.T
        for _ in range(12):
            mean = np.stack([self.spread(points[:, k]) for k in range(3)], axis=1) / self.degree[:, None]
            off = np.linalg.norm(points - mean, axis=1)
            most = worst * np.median(np.linalg.norm(points[a] - points[b], axis=1))
            if not (off > most).any():
                break
            points = np.where((off > most)[:, None], mean, points)
        return points


def _shares(points, tris, tri, place):
    a, b, c = (points[tris[tri, k]] for k in range(3))
    whole = np.cross(b - a, c - a)
    size = np.maximum(np.einsum("ij,ij->i", whole, whole), 1e-30)
    u = np.einsum("ij,ij->i", np.cross(c - b, place - b), whole) / size
    v = np.einsum("ij,ij->i", np.cross(a - c, place - c), whole) / size
    return np.stack([u, v, 1 - u - v], axis=1)


def _nearest(tree, spots):
    found = [tree.find_nearest(s) for s in spots.tolist()]
    return np.array([f[0] for f in found]), np.array([f[2] for f in found])


class Ways:
    """How every point of a sock slides to the toes: for each level the place on the leg it comes by."""

    def __init__(self, net, leg, tris, mm):
        far = net.walk(net.rim)
        tip = int(far.argmax())
        near = net.walk([tip])
        self.cap = near <= CAP * mm
        u = net.field(np.flatnonzero(self.cap), net.rim)
        p, t = net.points, net.tris
        a, b, c = (p[t[:, k]] for k in range(3))
        up = np.cross(b - a, c - a)
        size = np.maximum(np.einsum("ij,ij->i", up, up), 1e-30)[:, None]
        slope = (
            sum(np.cross(up, side) * u[t[:, k], None] for k, side in enumerate((c - b, a - c, b - a))) / size
        )
        area = np.sqrt(size)
        grad, weight = np.zeros_like(p), np.zeros((len(p), 1))
        for k in range(3):
            np.add.at(grad, t[:, k], slope * area)
            np.add.at(weight, t[:, k], area)
        grad /= weight
        # Down in even steps of u first, only to learn how long the ways are.
        many = 60
        levels = np.linspace(1, 0, many)
        here = p[net.rim]
        long = [0.0]
        for low in levels[1:]:
            there = self._down(net, here, u, grad, low)
            long.append(long[-1] + float(np.median(np.linalg.norm(there - here, axis=1))))
            here = there
        long = long[-1] - np.array(long)
        self.length = float(long[0])
        self.s = np.interp(u, levels[::-1], long[::-1])
        self.count = max(math.ceil(self.length / (LEVEL * mm)), 8) + 1
        self.levels = np.linspace(0, self.length, self.count)
        to_u = np.interp(self.levels, long[::-1], levels[::-1])
        tree = BVHTree.FromPolygons(leg.tolist(), tris.tolist())
        self.tri = np.zeros((self.count, len(p)), np.int32)
        self.share = np.zeros((self.count, len(p), 3), np.float32)
        here = p.copy()
        place, tri = _nearest(tree, here)
        share = _shares(leg, tris, tri, place)
        for k in range(self.count - 1, -1, -1):
            go = np.flatnonzero(self.s > self.levels[k])
            if len(go):
                here[go] = self._down(net, here[go], u, grad, to_u[k])
                spot, which = _nearest(tree, here[go])
                tri[go], share[go] = which, _shares(leg, tris, which, spot)
            self.tri[k], self.share[k] = tri, share
        self.tris = tris

    @staticmethod
    def _down(net, spots, u, grad, low):
        for _ in range(2):
            place, tri = _nearest(net.tree, spots)
            share = _shares(net.points, net.tris, tri, place)
            corners = net.tris[tri]
            now = (u[corners] * share).sum(axis=1)
            way = (grad[corners] * share[..., None]).sum(axis=1)
            step = way * ((now - low) / np.maximum((way**2).sum(axis=1), 1e-12))[:, None]
            size = np.linalg.norm(step, axis=1, keepdims=True)
            step *= np.minimum(1, 0.03 * np.ptp(net.points, axis=0).max() / np.maximum(size, 1e-12))
            spots = place - step
        return _nearest(net.tree, spots)[0]

    def at(self, s, leg, normals):
        """Where the points are that have slid to s, on the leg as it stands now, and the way out."""
        k = np.clip(s / self.levels[1], 0, self.count - 1.0001)
        low = k.astype(int)
        part = (k - low)[:, None]
        out, n = [0, 0], np.arange(len(s))
        for row, share in ((low, 1 - part), (low + 1, part)):
            corners = self.tris[self.tri[row, n]]
            w = self.share[row, n][..., None]
            for j, what in enumerate((leg, normals)):
                out[j] = out[j] + (what[corners] * w).sum(axis=1) * share
        return out[0], out[1] / np.maximum(np.linalg.norm(out[1], axis=1, keepdims=True), 1e-12)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _normals(points, tris):
    a, b, c = (points[tris[:, k]] for k in range(3))
    up, out = np.cross(b - a, c - a), np.zeros_like(points)
    for k in range(3):
        np.add.at(out, tris[:, k], up)
    return _unit(out)


def _cuff(ways, net, worn, down, away, ground, mm):
    """Where the hand has the rim: down the leg (0 to 1), then away from the toes (0 to 1)."""
    slid = ways.s - (ways.length + 70 * mm) * _ease(down)
    ring = np.maximum(slid, FOOT * mm)
    normals = _normals(worn, net.tris)
    place, out = ways.at(ring, worn, normals)
    front = ways.at(np.zeros(len(slid)), worn, normals)[0][ways.cap].mean(axis=0)
    deep = ways.at(np.full(len(slid), 60 * mm), worn, normals)[0].mean(axis=0)
    ahead = _unit(front - deep)
    place = net.even(place + out * 4 * mm + ahead * (ring - slid)[:, None], 3.0)[net.rim]
    far = 1.4 * ways.length * away
    # Held open while it goes over what still sits on the leg, and never crowded into a ring too small for it.
    wide = 12 * mm * np.clip((52 * down - 6) / 16, 0, 1) * max(0.0, 1 - far / (200 * mm))
    wide = max(wide, (OPEN * _round(net, net.points) - _round(net, place, True)) / (2 * math.pi))
    # Once off the toes it is drawn away along the ground and up, wherever the foot points.
    off = _unit(ahead * (1, 1, 0)) + np.array([0, 0, 0.6])
    place = place + _unit(place - place.mean(axis=0)) * wide
    place = net.spaced(place)
    place = place + off * far
    place[:, 2] = np.maximum(place[:, 2], ground + 10 * mm)
    return place


def _round(net, points, only=False):
    """How long the rim is; only: the points are just those of the rim."""
    if not only:
        points = points[net.rim]
    return float(np.linalg.norm(points[net.hem[:, 0]] - points[net.hem[:, 1]], axis=1).sum())


def _raw(x, kind=np.float32):
    return np.ascontiguousarray(x, kind).tobytes()


def _clear(sock):
    old = sock.modifiers.get(NAME)
    if old is None:
        return 0
    sock.modifiers.remove(old)
    for table in [o for o in bpy.data.objects if o.get(MARK) == sock.name]:
        mesh = table.data
        bpy.data.objects.remove(table)
        bpy.data.meshes.remove(mesh)
    return 1


def _socks(ctx, names):
    found = []
    for obj in toon_ops._targets(ctx, names, ("MESH",)):
        mine = (
            [obj]
            if stocking.MARK in obj
            else [o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name]
        )
        found += [o for o in mine if o not in found]
    if not found:
        raise ValueError("没有穿着的丝袜：先用 lookdev.stocking 穿上")
    return found


def _pieces(count, edges):
    mark = np.arange(count)
    while True:
        least = np.minimum(mark[edges[:, 0]], mark[edges[:, 1]])
        new = mark.copy()
        np.minimum.at(new, edges[:, 0], least)
        np.minimum.at(new, edges[:, 1], least)
        new = new[new]
        if np.array_equal(new, mark):
            return mark
        mark = new


def _read(ctx, obj):
    shown = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    n = len(shown.data.vertices)
    co, out = np.empty(3 * n), np.empty(3 * n)
    shown.data.vertices.foreach_get("co", co)
    shown.data.vertices.foreach_get("normal", out)
    world = np.array(shown.matrix_world)
    turn = np.linalg.inv(world[:3, :3])
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3], out.reshape(-1, 3) @ turn


def _ease(x):
    return x * x * (3 - 2 * x)


class Worn:
    """A stocking on its leg, frame by frame: where it lies and which way is out."""

    def __init__(self, ctx, sock):
        self.ctx, self.sock = ctx, sock
        self.body = bpy.data.objects.get(sock[stocking.MARK])
        if self.body is None:
            raise ValueError(f"{sock.name} 穿着的那条腿不见了")
        # Where it lies is known by how its points were tied to the leg.
        self.tie = np.stack([_layer(sock.data, f"v{k}", np.int32) for k in range(3)], axis=1)
        self.share = np.stack([_layer(sock.data, f"w{k}", np.float32) for k in range(3)], axis=1)
        self.lift = _layer(sock.data, "lift", np.float32)[:, None]

    def at(self, frame):
        """(points, the ways out, how low the leg is)"""
        self.ctx.scene.frame_set(frame)
        leg, normals = _read(self.ctx, self.body)
        place, out = ((x[self.tie] * self.share[..., None]).sum(axis=1) for x in (leg, normals))
        out = _unit(out)
        return place + out * self.lift, out, float(leg[:, 2].min())


class Job:
    """One of the socks of an object, as cloth."""

    def __init__(self, mine, faces, lies, mm, grip):
        self.mine, self.net = mine, Net(lies[mine], faces)
        if not len(self.net.rim):
            raise ValueError("袜子没有开口，脱不下来")
        self.ways = Ways(self.net, lies[mine], self.net.tris, mm)
        metres = 0.001 / mm
        thick = min(THICK * float(np.median(self.net.long)) * metres, 0.007)
        shape = _raw(lies[mine] * metres), _raw(faces, np.uint32), _raw(self.ways.s * metres)
        bridge = rust_host.load()
        if not hasattr(bridge, "Cloth"):
            raise ValueError(f"{rust_host.folder().name} 的 Rust 组件里没有布料，这个平台用不了")
        self.cloth = bridge.Cloth(*shape, snug=0.9, thick=thick, grip=grip[0], stick=grip[1])


def _split(sock, lies, near):
    """[(points, faces)] of the socks of one object, or only of the one next to a thing."""
    n = len(sock.data.vertices)
    faces = np.array([tuple(f.vertices) for f in sock.data.polygons if len(f.vertices) == 4])
    part = _pieces(n, np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]]]))
    which = np.unique(part)
    if near:
        spot = np.array(near.matrix_world.translation)
        which = [part[np.linalg.norm(lies - spot, axis=1).argmin()]]
    out = []
    for name in which:
        mine, to = np.flatnonzero(part == name), np.full(n, -1)
        to[mine] = np.arange(len(mine))
        out.append((mine, to[faces[part[faces[:, 0]] == name]]))
    return out


def _play(ctx, sock, first, frames, near, mm, grip, act, ground=None):
    """Works one stocking out and hangs the table on it. Gives the worst share of edges that pierce it.

    act(job, k, lies, out) says what is done to it in frame k:
    (points held, where to, balls under it).
    """
    _clear(sock)
    worn, fps = Worn(ctx, sock), ctx.scene.render.fps / ctx.scene.render.fps_base
    lies, out, sole = worn.at(first)
    if ground is not None:
        ground = ground if ground > -1e5 * mm else min(sole, 0.0)
    jobs = [Job(*one, lies, mm, grip) for one in _split(sock, lies, near)]
    n, metres, worst = len(lies), 0.001 / mm, 0.0
    table = np.zeros((frames + 1, n, 3), np.float32)
    moved = np.zeros((frames + 1, n), np.float32)
    table[0], skin = lies, lies - out * GAP * mm
    for k in range(1, frames + 1):
        lies, out, _ = worn.at(first + k)
        new = lies - out * GAP * mm
        table[k] = lies
        for job in jobs:
            mine = job.mine
            held, goal, balls = act(job, k, lies[mine], out[mine], ground)
            raw = job.cloth.frame(
                _raw(skin[mine] * metres), _raw(new[mine] * metres), _raw(job.net.tris, np.uint32),
                _raw(held, np.uint32), _raw(goal * metres), 1 / fps,
                None if ground is None else ground * metres, _raw(balls),
            )  # fmt: skip
            place = np.frombuffer(raw, np.float32).reshape(-1, 3) / metres
            off = np.linalg.norm(place - lies[mine], axis=1) / mm
            table[k, mine], moved[k, mine] = place, np.clip((off - 0.5) / 1.5, 0, 1)
            if k % 4 == 0 or k == frames:  # counting takes a while
                worst = max(worst, job.cloth.pierced() / len(job.net.edges))
        skin = new
    _hang(ctx, sock, table, moved, first)
    return worst


def _hang(ctx, sock, table, moved, first):
    total, n = moved.shape
    data = bpy.data.meshes.new(f"动·{sock.name}")
    data.vertices.add(total * n)
    data.vertices.foreach_set("co", table.ravel())
    data.attributes.new(MOVED, "FLOAT", "POINT").data.foreach_set("value", moved.ravel())
    keep = bpy.data.objects.new(data.name, data)
    keep[MARK] = sock.name
    ctx.scene.collection.objects.link(keep)
    keep.hide_render, keep.hide_viewport = True, False
    keep.hide_set(True)
    mod = sock.modifiers.new(NAME, "NODES")
    mod.node_group = tree = group()
    after = next(
        k
        for k, x in enumerate(sock.modifiers)
        if getattr(x, "node_group", None) and x.node_group.name.startswith(stocking.GROUP)
    )
    sock.modifiers.move(len(sock.modifiers) - 1, after + 1)
    mod = sock.modifiers[NAME]
    given = {"表": keep, "点数": n, "从": first, "到": first + total - 1}
    for item in tree.interface.items_tree:
        if item.in_out == "INPUT" and item.name in given:
            getattr(mod.properties.inputs, item.identifier).value = given[item.name]
    sock.update_tag()


NOTHING = np.empty(0, np.uint32), np.empty((0, 3)), np.empty((0, 10))


def _run(ctx, v):
    socks = _socks(ctx, v["objects"])
    if v["remove"]:
        done = sum(_clear(s) for s in socks)
        return Result(True, f"{done} 只丝袜又穿回去了", {"removed": done})
    scene, mm = ctx.scene, real_size.mm(ctx, 1.0)
    near, now = stocking._named(v["on"]), scene.frame_current
    fps = scene.render.fps / scene.render.fps_base
    first = int(v["start"]) or scene.frame_start
    slide, fall = max(round(v["seconds"] * fps), 2), round(v["fall"] * fps)

    def act(job, k, lies, _, ground):
        if k > slide:
            return NOTHING
        way = k / slide
        away = _ease(max(way - OVER, 0) / (1 - OVER))
        goal = _cuff(job.ways, job.net, lies, min(way / OVER, 1), away, ground, mm)
        return job.net.rim, goal, NOTHING[2]

    try:
        worst = max(
            _play(ctx, s, first, slide + fall, near, mm, (GRIP, STICK), act, v["ground"] * mm) for s in socks
        )
    finally:
        scene.frame_set(now)
    names, last = [s.name for s in socks], first + slide + fall
    return Result(
        True,
        f"{'、'.join(names)}：第 {first} 帧开始脱，第 {last} 帧停下",
        {"objects": names, "last": last, "pierced": round(worst, 4)},
    )


def _ball(ctx, sock, size, mm):
    """A ball of so many mm, with a coloured band to see it roll by."""
    name = f"球·{sock.name}"
    if old := bpy.data.objects.get(name):
        mesh = old.data
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(mesh)
    form, mesh = bmesh.new(), bpy.data.meshes.new(name)
    bmesh.ops.create_uvsphere(form, u_segments=48, v_segments=24, radius=size / 2 * mm)
    form.to_mesh(mesh)
    form.free()
    mesh.shade_smooth()
    ball = bpy.data.objects.new(name, mesh)
    ball[MARK] = sock.name
    ctx.scene.collection.objects.link(ball)
    return ball


def _run_ball(ctx, v):
    socks = _socks(ctx, v["objects"])
    if v["remove"]:
        done = sum(_clear(s) for s in socks)
        return Result(True, f"{done} 只丝袜里的球拿出来了", {"removed": done})
    scene, mm = ctx.scene, real_size.mm(ctx, 1.0)
    near, now = stocking._named(v["on"]), scene.frame_current
    fps = scene.render.fps / scene.render.fps_base
    first = int(v["start"]) or scene.frame_start
    frames = max(round(v["seconds"] * fps), 4)
    side = math.radians(v["side"])
    made, worst = [], 0.0
    for sock in socks:
        _clear(sock)
        ball, radius, been = _ball(ctx, sock, v["size"], mm), v["size"] / 2 * mm, {}
        ball.rotation_mode = "QUATERNION"

        def spot(job, k, lies, out, grown, ball=ball, radius=radius, been=been):
            """Down one side of the leg from the top, and up again."""
            net, ways = job.net, job.ways
            if "from" not in been:
                rim = net.points[net.rim]
                off = rim - rim.mean(axis=0)
                been["from"] = net.rim[(off @ np.array([math.sin(side), -math.cos(side), 0.0])).argmax()]
            low, high = v["low"] * ways.length, ways.length - 1.2 * radius
            s = low + (high - low) * (0.5 + 0.5 * math.cos(2 * math.pi * v["times"] * k / frames))
            all_ = np.full(len(lies), s)
            place, way = ways.at(all_, lies, out)
            p, up = place[been["from"]], _unit(way[been["from"]])
            return p + up * (radius * grown + (v["off"] * grown - 0.5) * mm), up

        def act(job, k, lies, out, _, ball=ball, been=been, radius=radius, spot=spot):
            rim = job.net.rim  # the elastic at the top stays where it is
            if been.setdefault("job", job) is not job:
                return rim, lies[rim], NOTHING[2]
            grown = _ease(min(k / (0.4 * fps), 1.0))
            to, up = spot(job, k, lies, out, grown)
            start = been.get("at")
            if start is None:
                start = to
            step = to - start
            turn = np.cross(up, step) / radius
            if (much := float(np.linalg.norm(turn))) > 1e-9:
                spun = Quaternion(Vector(turn / much), much)
                ball.rotation_quaternion = spun @ ball.rotation_quaternion
            ball.location = to
            ball.scale = [max(grown, 1e-3)] * 3
            for what in ("location", "rotation_quaternion", "scale"):
                ball.keyframe_insert(what, frame=first + k)
            been["at"] = to
            row = [*(start / mm / 1000), *(to / mm / 1000), radius / mm / 1000 * grown, *up]
            return rim, lies[rim], np.array([row])

        try:
            worst = max(worst, _play(ctx, sock, first, frames, near, mm, (0.3, 0.05), act))
        except Exception:
            mesh = ball.data
            bpy.data.objects.remove(ball)
            bpy.data.meshes.remove(mesh)
            raise
        finally:
            scene.frame_set(now)
        made.append(ball.name)
    last = first + frames
    return Result(
        True,
        f"{'、'.join(made)}：第 {first} 到 {last} 帧在袜子里滚",
        {"objects": [s.name for s in socks], "balls": made, "last": last, "pierced": round(worst, 4)},
    )


def _layer(mesh, name, kind):
    out = np.empty(len(mesh.vertices), kind)
    mesh.attributes[name].data.foreach_get("value", out)
    return out


REGISTRY.add(
    Operation(
        id="lookdev.stocking_off",
        label="脱丝袜",
        description="把穿好的丝袜整只脱下来：手拿着袜口往下翻，过脚跟，从脚尖拽走，松手掉在地上。照动画算一遍，时间轴随便拖",
        params=(
            Param("objects", "str", "丝袜或者穿着它的腿，逗号分隔；留空为选中的", default=""),
            Param("on", "str", "只脱离这个物体最近的那只；留空为都脱", default=""),
            Param("start", "int", "第几帧开始脱；0 为从头", default=0, min=0, max=1000000),
            Param("seconds", "float", "从袜口到离开脚尖要几秒", default=5.0, min=0.5, max=600.0),
            Param(
                "fall",
                "float",
                "离开脚以后再算几秒：掉下去，摊在地上；0 不算",
                default=1.2,
                min=0.0,
                max=60.0,
            ),
            Param(
                "ground", "float", "地面多高，毫米；默认是 0，腿更低就按脚底", default=-1e6, min=-1e6, max=1e6
            ),
            Param("remove", "bool", "穿回去", default=False),
        ),
        run=_run,
    )
)

REGISTRY.add(
    Operation(
        id="lookdev.stocking_ball",
        label="袜子里跑球",
        description="在穿好的丝袜和腿之间放一个球，沿着腿来回滚，把袜子从里面往外撑；球过去以后布自己合拢。"
        "照动画算一遍，时间轴随便拖",
        params=(
            Param("objects", "str", "丝袜或者穿着它的腿，逗号分隔；留空为选中的", default=""),
            Param("on", "str", "只管离这个物体最近的那只；留空为第一只", default=""),
            Param("size", "float", "球的直径，毫米", default=30.0, min=4.0, max=200.0),
            Param(
                "side",
                "float",
                "球在腿的哪一面，度：0 前，90 是 +X 边，180 后",
                default=0.0,
                min=-360.0,
                max=360.0,
            ),
            Param(
                "off",
                "float",
                "球离开皮肤多远，毫米；0 贴着滚，大一点布就在球上下绷成一张薄膜",
                default=0.0,
                min=0.0,
                max=100.0,
            ),
            Param("low", "float", "滚到多低：离脚尖的路占全长几分", default=0.4, min=0.1, max=0.9),
            Param("times", "float", "来回几趟", default=1.0, min=0.1, max=50.0),
            Param("start", "int", "第几帧开始；0 为从头", default=0, min=0, max=1000000),
            Param("seconds", "float", "一共几秒", default=5.0, min=0.5, max=600.0),
            Param("remove", "bool", "拿出来，袜子恢复原样", default=False),
        ),
        run=_run_ball,
    )
)
