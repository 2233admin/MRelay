# SPDX-License-Identifier: GPL-3.0-only
"""Takes a stocking off: pushed down it gathers in folds, goes over the heel, slips off the toes and falls.

Between the toes and the top a harmonic field is laid over the cloth. It has no peaks of its own, not at
the heel either, so whoever walks down it from anywhere arrives at the toes: these are the ways the cloth can
slide. The top is pushed along them; the cloth above the place where it still sits is squeezed to a fifth of
its length, and what is too much stands up in folds (as at a joint: a wave of length L that takes
up the share e of the cloth is L / pi * sqrt(e) high). When all of it is off the toes it falls as loose cloth.

It is worked out once along the animation and kept as a table, so the timeline can be dragged freely.
"""

import math

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, stocking, toon_nodes, toon_ops

GROUP, VERSION, MARK = "MRelay 脱袜子", 1, "mrelay_peel"
NAME, MOVED = "脱袜子", "moved"
FOLD = 30.0  # mm of cloth in one fold
CAP = 14.0  # mm at the toes that stay together as the end of the sock
LEVEL = 9.0  # mm between the noted places on a way down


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


class Net:
    """One sock as points and faces, lying as it was put on."""

    def __init__(self, points, faces):
        self.points, self.faces = points, faces
        sides = np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)])
        sides.sort(axis=1)
        self.edges, count = np.unique(sides, axis=0, return_counts=True)
        self.rim = np.unique(self.edges[count == 1])
        self.long = np.linalg.norm(points[self.edges[:, 0]] - points[self.edges[:, 1]], axis=1)
        self.tris = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        self.tree = BVHTree.FromPolygons(points.tolist(), self.tris.tolist())
        self.degree = np.bincount(self.edges.ravel(), minlength=len(points)).astype(float)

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

    def noise(self, dice, rounds):
        """Smooth noise over the cloth, mostly between -1 and 1."""
        x = dice.normal(size=len(self.points))
        for _ in range(rounds):
            x = 0.5 * x + 0.5 * self.spread(x) / self.degree
        return (x - x.mean()) / max(x.std(), 1e-12) / 1.6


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


def squeeze(s, length, top, tight, soft):
    """Where cloth from s (0 at the toes) lies when its top has been pushed to top, and how squeezed."""
    fine = np.linspace(0, length, 400)

    def lies(start):
        k = np.clip((fine - start) / soft, 0, 1)
        share = 1 + (tight - 1) * k * k * (3 - 2 * k)
        return share, np.concatenate([[0], np.cumsum((share[1:] + share[:-1]) / 2) * fine[1]])

    low, high = -soft - length, length
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if lies(mid)[1][-1] < top else (low, mid)
    share, where = lies(high)
    return np.interp(s, fine, where), np.interp(s, fine, share)


def _outside(points, leg, normals, tris, which, gap):
    """Moves the points asked for out of the leg."""
    which = np.flatnonzero(which)
    if not len(which):
        return points
    place, tri = _nearest(BVHTree.FromPolygons(leg.tolist(), tris.tolist()), points[which])
    out = normals[tris[tri]].mean(axis=1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    deep = np.einsum("ij,ij->i", points[which] - place, out)
    near = np.linalg.norm(points[which] - place, axis=1) < 25 * gap
    points[which] += out * np.where(near, np.maximum(gap - deep, 0), 0)[:, None]
    return points


def _shape(ways, net, leg, normals, went, look, mm):
    """The sock when its top has come so far down: (points, how much each has moved)."""
    waver, lean, tight = look
    length = ways.length
    stop = tight * (length - 45 * mm) + 45 * mm
    top = max(length - went, stop)
    past = max(stop - (length - went), 0.0)
    s = np.minimum(ways.s, length)
    where, share = squeeze(s, length, top, tight, 26 * mm)
    much = np.clip((1 - share) / (1 - tight), 0, 1)
    slid = where - past + 7 * mm * lean * much * min((length - top) / (60 * mm), 1)
    # An empty foot stays as wide as the foot was there: it does not follow the toes to a point.
    ring = np.maximum(slid, np.minimum(s, 60 * mm))
    place, out = ways.at(ring, leg, normals)
    # Off the toes it goes on the way the foot points, and closes behind them.
    front = ways.at(np.zeros(len(s)), leg, normals)[0]
    middle = front[ways.cap].mean(axis=0)
    deep = ways.at(np.full(len(s), min(60 * mm, length / 2)), leg, normals)[0].mean(axis=0)
    ahead = middle - deep
    ahead /= max(np.linalg.norm(ahead), 1e-12)
    over = ring - slid
    wave = np.sin(2 * np.pi * s / (FOLD * mm) + 2.6 * waver)
    high = FOLD * mm / np.pi * np.sqrt(np.maximum(1 - share, 0)) * 0.8
    lift = (0.6 + 1.4 * much) * mm + high * (1 + wave) / 2 * (1 + 0.35 * lean)
    empty = _ease(np.clip(over / (90 * mm), 0, 1))
    place = place + out * (lift * (1 - 0.5 * empty))[:, None]
    flat = place - middle
    up = np.linalg.eigh(np.cov((flat - ahead * (flat @ ahead)[:, None])[s > 40 * mm].T))[1][:, 1]
    place = place - up * (0.55 * empty * (flat @ up))[:, None] + ahead * over[:, None]
    place = net.even(place, 4.0)
    place = _outside(place, leg, normals, ways.tris, over > 0, 1.5 * mm)
    moved = np.clip((s - where + past) / (1.5 * mm), 0, 1)
    return place, moved


def _drop(points, faces, rest, frames, fps, ground, mm):
    """Lets the empty sock fall: [points] for each of the frames.

    Position based dynamics (Mueller and others, 2007): threads hardly stretch but fold easily. Layers are not
    kept apart one by one; where too much cloth is crowded into one place it is pressed outwards.
    """
    sides = [faces[:, [k, (k + 1) % 4]] for k in range(4)] + [faces[:, [0, 2]], faces[:, [1, 3]]]
    a, b = np.unique(np.sort(np.concatenate(sides), axis=1), axis=0).T
    n = len(points)
    many = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)[:, None]
    long = 0.85 * np.linalg.norm(rest[a] - rest[b], axis=1)  # off the leg it draws together
    x, speed, out = points.copy(), np.zeros_like(points), []
    parts = 8
    dt = 1 / fps / parts
    cell = 5 * mm
    full = 14.0  # points in one cell from where it presses

    def together(rows, value):
        return np.stack([np.bincount(rows, value[:, k], n) for k in range(3)], axis=1)

    for _ in range(frames):
        for _ in range(parts):
            speed[:, 2] -= 9810 * mm * dt
            speed *= 1 - 1.5 * dt
            new = x + speed * dt
            for _ in range(5):
                way = new[b] - new[a]
                now = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
                off = (now - long) / now
                off = np.where(off > 0, off, 0.12 * np.maximum(off, -1))[:, None] * way * 0.5
                new += (together(a, off) - together(b, off)) / many * 1.5
                new[:, 2] = np.maximum(new[:, 2], ground + 0.8 * mm)
            # Nylon is springy: the smallest crumples do not last.
            new += 0.12 * ((together(a, new[b]) + together(b, new[a])) / many - new)
            low = new.min(axis=0) - 2 * cell
            at = (new - low) / cell
            base = np.floor(at).astype(int)
            part = at - base
            size = base.max(axis=0) + 3
            crowd = np.zeros(size)
            corners = [np.array([k >> 2, (k >> 1) & 1, k & 1]) for k in range(8)]
            for c in corners:
                share = np.prod(np.where(c, part, 1 - part), axis=1)
                np.add.at(crowd, tuple((base + c).T), share)
            press = np.maximum(crowd / full - 1, 0)
            push = np.stack(np.gradient(np.minimum(press, 2.0)), axis=-1)
            here = np.zeros_like(new)
            for c in corners:
                share = np.prod(np.where(c, part, 1 - part), axis=1)
                here += push[tuple((base + c).T)] * share[:, None]
            new -= np.clip(here * 0.25 * mm, -0.4 * mm, 0.4 * mm)
            lies = new[:, 2] < ground + 1.2 * mm
            new[:, 2] = np.maximum(new[:, 2], ground + 0.8 * mm)
            new[lies, :2] = x[lies, :2] + 0.25 * (new[lies, :2] - x[lies, :2])
            speed = (new - x) / dt
            x = new
        smooth = x.copy()
        for _ in range(3):
            smooth = 0.4 * smooth + 0.6 * (together(a, smooth[b]) + together(b, smooth[a])) / many
        out.append(smooth)
    return out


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


def _run(ctx, v):
    socks = _socks(ctx, v["objects"])
    if v["remove"]:
        done = sum(_clear(s) for s in socks)
        return Result(True, f"{done} 只丝袜又穿回去了", {"removed": done})
    scene, mm = ctx.scene, real_size.mm(ctx, 1.0)
    near, now, made = stocking._named(v["on"]), scene.frame_current, []
    fps = scene.render.fps / scene.render.fps_base
    first = int(v["start"]) or scene.frame_start
    slide = max(round(v["seconds"] * fps), 2)
    fall = round(v["fall"] * fps)
    for sock in socks:
        _clear(sock)
        body = bpy.data.objects.get(sock[stocking.MARK])
        if body is None:
            raise ValueError(f"{sock.name} 穿着的那条腿不见了")
        n = len(sock.data.vertices)
        rest = np.empty(3 * n)
        sock.data.vertices.foreach_get("co", rest)
        rest = rest.reshape(-1, 3)
        faces = np.array([tuple(f.vertices) for f in sock.data.polygons if len(f.vertices) == 4])
        part = _pieces(n, np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]]]))
        # Where the leg was when the stocking was put on is known by how its points were tied to it.
        tie = np.stack([_layer(sock.data, f"v{k}", np.int32) for k in range(3)], axis=1)
        share = np.stack([_layer(sock.data, f"w{k}", np.float32) for k in range(3)], axis=1)
        body.data.calc_loop_triangles()
        shown = body.evaluated_get(ctx.evaluated_depsgraph_get()).data
        shown.calc_loop_triangles()
        tris = np.array([tuple(t.vertices) for t in shown.loop_triangles])
        dice = np.random.default_rng(v["seed"])
        scene.frame_set(first)
        leg, _ = _read(ctx, body)
        lies = (leg[tie] * share[..., None]).sum(axis=1)
        which = np.unique(part)
        if near:
            spot = np.array(near.matrix_world.translation)
            which = [part[np.linalg.norm(lies - spot, axis=1).argmin()]]
        del rest
        total = slide + fall + 1
        table = np.zeros((total, n, 3), np.float32)
        moved = np.zeros((total, n), np.float32)
        jobs = []
        for name in which:
            mine = np.flatnonzero(part == name)
            to = np.full(n, -1)
            to[mine] = np.arange(len(mine))
            its = to[faces[part[faces[:, 0]] == name]]
            net = Net(lies[mine], its)
            if not len(net.rim):
                raise ValueError("袜子没有开口，脱不下来")
            look = net.noise(dice, 60), net.noise(dice, 900), v["tight"]
            jobs.append((mine, its, net, Ways(net, leg, tris, mm), look))
        ends = {}
        for k in range(slide + 1):
            scene.frame_set(first + k)
            leg, normals = _read(ctx, body)
            for job, (mine, _, net, ways, look) in enumerate(jobs):
                whole = ways.length + 25 * mm
                went = whole * _ease(k / slide)
                place, much = _shape(ways, net, leg, normals, went, look, mm)
                table[k, mine], moved[k, mine] = place, much
                ends[job] = place
        if fall:
            ground = v["ground"] * mm if v["ground"] > -1e5 else min(float(leg[:, 2].min()), 0.0)
            for job, (mine, its, net, _, _) in enumerate(jobs):
                shapes = _drop(ends[job], its, net.points, fall, fps, ground, mm)
                table[slide + 1 :, mine] = np.array(shapes)[:fall]
                moved[slide + 1 :, mine] = 1
        scene.frame_set(now)
        data = bpy.data.meshes.new(f"脱·{sock.name}")
        data.vertices.add(total * n)
        data.vertices.foreach_set("co", table.ravel())
        data.attributes.new(MOVED, "FLOAT", "POINT").data.foreach_set("value", moved.ravel())
        keep = bpy.data.objects.new(data.name, data)
        keep[MARK] = sock.name
        scene.collection.objects.link(keep)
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
        made.append(sock.name)
    ctx.view_layer.update()
    last = first + slide + fall
    return Result(
        True, f"{'、'.join(made)}：第 {first} 帧开始脱，第 {last} 帧停下", {"objects": made, "last": last}
    )


def _layer(mesh, name, kind):
    out = np.empty(len(mesh.vertices), kind)
    mesh.attributes[name].data.foreach_get("value", out)
    return out


REGISTRY.add(
    Operation(
        id="lookdev.stocking_off",
        label="脱丝袜",
        description="把穿好的丝袜整只脱下来：往下推，堆出褶子，过脚跟，从脚尖出来，掉在地上。照动画算一遍，时间轴随便拖",
        params=(
            Param("objects", "str", "丝袜或者穿着它的腿，逗号分隔；留空为选中的", default=""),
            Param("on", "str", "只脱离这个物体最近的那只；留空为都脱", default=""),
            Param("start", "int", "第几帧开始脱；0 为从头", default=0, min=0, max=1000000),
            Param("seconds", "float", "从袜口到离开脚尖要几秒", default=2.5, min=0.1, max=600.0),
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
            Param("tight", "float", "堆得多紧：堆起来的布剩原来的几分长", default=0.2, min=0.08, max=0.8),
            Param("seed", "int", "换一种褶子", default=1, min=0, max=100000),
            Param("remove", "bool", "穿回去", default=False),
        ),
        run=_run,
    )
)
