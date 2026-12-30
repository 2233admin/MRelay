# SPDX-License-Identifier: GPL-3.0-only
"""Knits a thing out of real yarn, loop by loop: a sheer stocking, a woollen sock, a ball to show either.

One long yarn goes round for every row, and each of its loops hangs in the row before. Every point of it is
tied to a triangle below, so the knitting stretches and bends with the thing. The yarn is kept as one line;
how many fibres it is twisted from, how thick and how loose they are is made from that line by nodes and can
be turned later.

The shape of the loop is the common one for plain knitting: round the row as t + a sin 2t, along the thing as
cos t, in and out as cos 2t. After the look of Sakura Rabbit's white stockings; all code here is our own.
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_tears, real_size, thick, toon_nodes

GROUP, VERSION = "MRelay 针织", 1
MOST = 3_500_000  # points of yarn
# Loop width, row height, yarn radius: mm; fibres, plies, fuzz per cm2 and its length, mm; colour, roughness.
LOOPS = {
    "白丝": (1.15, 0.92, 0.070, 4, 1, 4, 1.2, (0.93, 0.92, 0.94), 0.22),
    "黑丝": (1.15, 0.92, 0.060, 4, 1, 4, 1.2, (0.012, 0.011, 0.013), 0.25),
    "棉袜": (2.0, 1.55, 0.30, 24, 2, 25, 1.8, (0.80, 0.78, 0.74), 0.7),
    "毛衣": (4.7, 4.0, 1.12, 42, 3, 60, 3.4, (0.24, 0.30, 0.41), 0.6),
}


def group():
    """Seats the line of the yarn on its thing, then twists it from fibres."""
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "底下", "NodeSocketObject")
    for name, value in (("粗", 0.0001), ("捻", 0.003), ("松散", 0.3), ("纤维粗", 0.5), ("离开", 0.0)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    for name, value in (("纤维", 4), ("股", 1)):
        socket(tree, name, "NodeSocketInt", default=value, low=1, high=200)
    socket(tree, "料", "NodeSocketMaterial")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    where, out = thick.seat(t, i["底下"])
    out = vec("NORMALIZE", out)
    place = vec("ADD", where, vec("SCALE", out, m("ADD", own("lift"), i["离开"])))
    # A loose hair starts at the yarn and stands away from it by its own way.
    place = vec("ADD", place, own("away", "FLOAT_VECTOR"))
    line = t.node("GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Position": place}).outputs[0]
    given = {"Geometry": line, "Name": "up", "Value": out}
    line = t.node("GeometryNodeStoreNamedAttribute", given, data_type="FLOAT_VECTOR").outputs[0]
    hair = m("GREATER_THAN", own("hair"), 0.5)
    parts = t.node("GeometryNodeSeparateGeometry", {0: line, 1: hair}, domain="CURVE").outputs

    many = t.node(
        "GeometryNodeDuplicateElements", {"Geometry": parts[1], "Amount": i["纤维"]}, domain="SPLINE"
    )
    k = many.outputs[1]
    along = t.node("GeometryNodeInputTangent").outputs[0]
    up = own("up", "FLOAT_VECTOR")
    up = vec("NORMALIZE", vec("SUBTRACT", up, vec("SCALE", along, vec("DOT_PRODUCT", up, along))))
    side = vec("CROSS_PRODUCT", along, up)
    ply = m("MODULO", k, i["股"])
    inside = m("FLOOR", m("DIVIDE", k, i["股"]))
    each = m("MAXIMUM", m("DIVIDE", i["纤维"], i["股"]), 1.0)
    turn = m("DIVIDE", m("MULTIPLY", own("run"), math.tau), m("MAXIMUM", i["捻"], 1e-9))
    lone = m("LESS_THAN", i["股"], 1.5)

    def ring(angle, far):
        a = vec("SCALE", up, m("MULTIPLY", m("COSINE", angle), far))
        return vec("ADD", a, vec("SCALE", side, m("MULTIPLY", m("SINE", angle), far)))

    # The plies wind round each other, the fibres round their ply the other way; none quite keeps its place.
    big = ring(
        m("ADD", turn, m("DIVIDE", m("MULTIPLY", ply, math.tau), i["股"])), m("MULTIPLY", i["粗"], 0.52)
    )
    big = vec("SCALE", big, m("SUBTRACT", 1.0, lone))
    room = m("MULTIPLY", i["粗"], m("MULTIPLY_ADD", lone, 0.14, 0.48))
    far = m("MULTIPLY", room, m("SQRT", m("DIVIDE", m("ADD", inside, 0.5), each)))
    far = t.node("ShaderNodeMix", {0: lone, 2: far, 3: room}).outputs[0]
    stray = m("SINE", m("MULTIPLY_ADD", turn, 0.45, m("MULTIPLY_ADD", k, 1.7, own("beat"))))
    far = m("MULTIPLY", far, m("MULTIPLY_ADD", stray, i["松散"], 1.0))
    small = ring(m("MULTIPLY_ADD", turn, -1.6, m("MULTIPLY", inside, 2.4)), far)
    twisted = t.node(
        "GeometryNodeSetPosition", {"Geometry": many.outputs[0], "Offset": vec("ADD", big, small)}
    ).outputs[0]
    size = m("MULTIPLY", m("MULTIPLY", i["粗"], i["纤维粗"]), 1.0)
    twisted = t.node("GeometryNodeSetCurveRadius", {"Curve": twisted, "Radius": size}).outputs[0]
    tip = m("MULTIPLY_ADD", t.node("GeometryNodeSplineParameter").outputs[0], -0.7, 1.0)
    loose = t.node(
        "GeometryNodeSetCurveRadius", {"Curve": parts[0], "Radius": m("MULTIPLY", own("hair_size"), tip)}
    ).outputs[0]
    both = t.node("GeometryNodeJoinGeometry")
    tree.links.new(twisted, both.inputs[0])
    tree.links.new(loose, both.inputs[0])
    t.node(
        "NodeGroupOutput",
        {0: t.node("GeometryNodeSetMaterial", {0: both.outputs[0], "Material": i["料"]}).outputs[0]},
    )
    return tree


def _solve(rows, cols, w, n, fixed, value):
    """The evenest field through the fixed values, by conjugate gradients: Blender has no sparse solver."""
    diag = np.bincount(rows, w, n)
    free = ~fixed & (diag > 0)

    def pull(x):
        return np.where(free, diag * x - np.bincount(rows, w * x[cols], n), 0.0)

    x = np.where(fixed, value, 0.5)
    r = -pull(x)
    z = r / np.maximum(diag, 1e-30)
    p, rz = z.copy(), float(r @ z)
    start = max(rz, 1e-30)
    for _ in range(6000):
        q = pull(p)
        a = rz / max(float(p @ q), 1e-300)
        x, r = x + a * p, r - a * q
        z = r / np.maximum(diag, 1e-30)
        rz, old = float(r @ z), rz
        if rz < 1e-14 * start:
            break
        p = z + rz / old * p
    return x


def _ends(points, tris):
    """(the points where it is cast on, the point where it is cast off)."""
    edge = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    lone, count = np.unique(edge, axis=0, return_counts=True)
    rim = np.unique(lone[count == 1])
    long = np.ptp(points, axis=0)
    if len(rim) >= 3:
        # Of several openings the one that lies highest is where it is put on.
        near = rim[points[rim, 2] > points[rim, 2].max() - 0.04 * long.max()]
        first = np.isin(np.arange(len(points)), near)
        return first, int(np.linalg.norm(points - points[near].mean(0), axis=1).argmax())
    # A closed thing is knitted sideways: the ends, where the loops crowd, lie left and right.
    a, b = int(points[:, 0].argmax()), int(points[:, 0].argmin())
    return np.linalg.norm(points - points[a], axis=1) < 0.03 * long.max(), b


def _ring(points, normals, tris, field, level):
    """The longest closed line at one height, in order, with the ways out."""
    n, d = len(points), field - level
    above = (d[tris] > 0).sum(1)
    t = tris[(above == 1) | (above == 2)]
    if len(t) < 3:
        return None
    s = d[t] > 0
    odd = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1))
    r = np.arange(len(t))
    o, a, b = t[r, odd], t[r, (odd + 1) % 3], t[r, (odd + 2) % 3]
    ends = np.stack([np.minimum(o, a) * n + np.maximum(o, a), np.minimum(o, b) * n + np.maximum(o, b)], 1)
    keys, idx = np.unique(ends, return_inverse=True)
    idx = idx.reshape(-1, 2)
    order = np.argsort(idx.ravel(), kind="stable")
    count = np.bincount(idx.ravel(), minlength=len(keys))
    first = np.r_[0, count.cumsum()]
    used, best = np.zeros(len(t), bool), []
    for begin in range(len(t)):
        if used[begin]:
            continue
        loop, at, piece = [], idx[begin, 0], begin
        while piece is not None:
            used[piece] = True
            loop.append(at)
            at = idx[piece, 1] if idx[piece, 0] == at else idx[piece, 0]
            piece = next((q for q in order[first[at] : first[at + 1]] // 2 if not used[q]), None)
        best = max(best, loop, key=len)
    if len(best) < 4:
        return None
    p, q = keys[best] // n, keys[best] % n
    w = (d[p] / (d[p] - d[q]))[:, None]
    return points[p] * (1 - w) + points[q] * w, normals[p] * (1 - w) + normals[q] * w


def _even(line, ways, many, before, turn):
    """A ring in equal steps, each as near as can be to the step before it on the last ring."""
    lengths = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
    c = np.r_[0, lengths.cumsum()]

    def lay(start):
        s = (start + turn * np.arange(many) / many * c[-1]) % c[-1]
        return [
            np.stack([np.interp(s, c, np.r_[q[:, k], q[:1, k]]) for k in range(3)], 1) for q in (line, ways)
        ]

    if before is None:
        return lay(0.0)
    start = c[int(np.linalg.norm(line - before[0], axis=1).argmin())]
    for _ in range(4):
        # Slid along itself until it lies straight below: a jump here would show as a band.
        g = lay(start)[0]
        along = np.roll(g, -1, 0) - np.roll(g, 1, 0)
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
        start += turn * float(((before - g) * along).sum(1).mean())
    return lay(start)


class Net:
    """Rows and columns laid over a thing: where the loop so far round and so far along lies."""

    def __init__(self, points, normals, tris, wide):
        n = len(points)
        first, last = _ends(points, tris)
        rows, cols, w = [], [], []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u, v = points[tris[:, a]] - points[tris[:, c]], points[tris[:, b]] - points[tris[:, c]]
            area = np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-30)
            k = np.clip((u * v).sum(1) / area, 1e-3, 1e3) / 2
            rows += [tris[:, a], tris[:, b]]
            cols += [tris[:, b], tris[:, a]]
            w += [k, k]
        size = np.linalg.norm(points[tris[:, 0]] - points[tris[:, 1]], axis=1).mean()
        fixed = first | (np.linalg.norm(points - points[last], axis=1) < 1.2 * size)
        fixed[last] = True
        if first[last] or first.sum() >= n - 1:
            raise ValueError("看不出从哪头织到哪头：要一个筒状的网格（袜子、袖子），或者一个封闭的球")
        x = _solve(*(np.concatenate(k) for k in (rows, cols, w)), n, fixed, np.where(first, 0.0, 1.0))
        levels = np.unique(
            np.r_[np.linspace(0.0015, 0.9, 360), np.quantile(x, np.linspace(0.002, 0.9995, 360))]
        )
        kept = [levels[0]]
        for level in levels[1:]:  # rings that lie on top of each other would show as a seam
            if level - kept[-1] > 0.0012 * min(1, 12 * (1 - level) + 0.02):
                kept.append(level)
        rings = [r for r in (_ring(points, normals, tris, x, k) for k in kept if k < 1) if r]
        if len(rings) < 4:
            raise ValueError("网格太粗，织不出来：先细分一下")
        # Not the longest: a ring that goes slantwise over a heel would make the leg too close.
        around = np.quantile([np.linalg.norm(np.roll(p, -1, 0) - p, axis=1).sum() for p, _ in rings], 0.8)
        self.wales = max(8, round(around / wide))
        if (
            2 * self.wales * PER > MOST
        ):  # said before the rings are laid out: they alone would fill the memory
            raise ValueError(f"loop 太小：一圈要织 {self.wales} 针，太多了，把 loop 调大")
        self.fine = max(1, math.ceil(200 / self.wales))
        many = self.wales * self.fine
        lines, ways = [], []
        for line, way in rings:
            before = lines[-1] if lines else None
            both = [_even(line, way, many, before, turn) for turn in (1, -1)]
            g, h = min(both, key=lambda k: ((k[0] - before) ** 2).sum()) if lines else both[0]
            lines.append(g)
            ways.append(h)
        # The end is drawn together over the tip.
        g, h, mid = lines[-1], ways[-1], lines[-1].mean(0)
        tip = points[last] - mid
        for a in np.linspace(0, math.pi / 2 * 0.97, 9)[1:]:
            lines.append(mid + (g - mid) * math.cos(a) + tip * math.sin(a))
            ways.append(h * math.cos(a) + normals[last] * math.sin(a))
        self.lines, self.ways = np.array(lines), np.array(ways)
        gap = np.linalg.norm(np.diff(self.lines, axis=0), axis=2).mean(1)
        self.along = np.r_[0, gap.cumsum()]

    def at(self, u, far):
        """The place u columns round and so far along."""
        far = np.clip(far, 0, self.along[-1])
        i = np.clip(np.searchsorted(self.along, far) - 1, 0, len(self.along) - 2)
        w = ((far - self.along[i]) / np.maximum(self.along[i + 1] - self.along[i], 1e-12))[..., None]
        many = self.wales * self.fine
        c = (u * self.fine) % many
        j = np.floor(c).astype(int) % many
        e, k = (c - np.floor(c))[..., None], (j + 1) % many
        low = self.lines[i, j] * (1 - e) + self.lines[i, k] * e
        high = self.lines[i + 1, j] * (1 - e) + self.lines[i + 1, k] * e
        return low * (1 - w) + high * w


def material(name, colour, rough):
    """The yarn's own material: works on any curve, not only on what is knitted here."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    given = mat.node_tree.nodes["Principled BSDF"].inputs
    given["Base Color"].default_value = (*colour, 1)
    given["Roughness"].default_value = rough
    silk = rough < 0.4
    given["Transmission Weight"].default_value = 0.35 if silk and max(colour) > 0.3 else 0.0
    given["IOR"].default_value = 1.5
    given["Sheen Weight"].default_value = 0.15 if silk else 0.5
    return mat


def _tied(points, tris, spots):
    """The triangle below each spot and the weights of its corners."""
    tree = BVHTree.FromPolygons(points.tolist(), tris.tolist())
    find = tree.find_nearest
    hits = [find(s) for s in spots.tolist()]
    tri = tris[np.fromiter((h[2] for h in hits), int, len(hits))]
    place = np.array([h[0] for h in hits])
    a, b, c = (points[tri[:, k]] for k in range(3))
    whole = np.cross(b - a, c - a)
    size = np.maximum((whole * whole).sum(1), 1e-30)
    u = (np.cross(c - b, place - b) * whole).sum(1) / size
    v = (np.cross(a - c, place - c) * whole).sum(1) / size
    return tri, np.stack([u, v, 1 - u - v], 1)


def _mine(obj):
    # By what it hangs from, not by the name kept in it: a thing may be renamed.
    return [o for o in bpy.data.objects if MARK in o and o.parent == obj]


def _clear(gone):
    for o in gone:
        data, mats = o.data, [k for k in o.data.materials if k]
        bpy.data.objects.remove(o)
        if data.users == 0:
            bpy.data.hair_curves.remove(data)
        for mat in mats:
            if mat.users == 0 and mat.asset_data is None:
                bpy.data.materials.remove(mat)
    return len(gone)


MARK, HIGH, PER = "mrelay_knit", "mrelay_knit_high", 14


def _knit(ctx, obj, v, mm):
    wide, high, fat, fibres, plies, fuzz, long, colour, rough = LOOPS[v["preset"]]
    own_colour = eye_tears._linear(v["color"]) if v["color"] else (*colour, 1)  # a wrong one stops here
    scale = (v["loop"] or wide) / wide
    wide, high = wide * scale * mm, high * scale * mm
    fat = (v["thick"] or fat * scale) * mm
    ground = thick._Ground(ctx, obj)
    points = np.array([tuple(p) for p in ground.points])
    normals = np.array([tuple(p) for p in ground.normals])
    tris = np.array(ground.tris)
    net = Net(points, normals, tris, wide)
    rows = max(2, int(net.along[-1] / high))
    if rows * net.wales * PER > MOST:
        least = wide / mm * math.sqrt(rows * net.wales * PER / MOST)
        raise ValueError(
            f"{obj.name} 要织 {rows} 行、每行 {net.wales} 针，太多了；loop 至少写 {least:.2f}（毫米）"
        )
    t = np.arange(net.wales * PER + 1) / PER * 2 * np.pi
    u = t / (2 * np.pi) + 0.235 * np.sin(2 * t)
    far = (np.arange(rows)[:, None] + 0.4 - 0.80 * np.cos(t)[None]) * high
    spots = net.at(np.broadcast_to(u, far.shape), far)
    tri, share = _tied(points, tris, spots.reshape(-1, 3))
    lift = np.tile(fat * 1.7 - fat * 0.6 * np.cos(2 * t), rows)
    run = np.concatenate([np.zeros((rows, 1)), np.linalg.norm(np.diff(spots, axis=1), axis=2)], 1).cumsum(1)
    dice = np.random.default_rng(v["seed"])
    beat = np.repeat(dice.uniform(0, 6.28, rows), len(t))

    # Loose hairs, tied to the yarn where they grow.
    area = np.linalg.norm(
        np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]]), axis=1
    )
    hairs = min(400_000, int(fuzz * v["fuzz"] * area.sum() / 2 / (10 * mm) ** 2))
    root = dice.integers(0, len(lift), hairs)
    way = dice.normal(0, 1, (hairs, 3)) + 1.1 * normals[tri[root, 0]]
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    size = long * mm * (0.35 + 0.9 * dice.random(hairs) ** 2.5)
    bend = dice.normal(0, 0.45, (hairs, 3))
    s = np.linspace(0, 1, 6)[None, :, None]
    away = (size[:, None, None] * (s * way[:, None] + s * s * bend[:, None])).reshape(-1, 3)
    back = np.array(obj.matrix_world.to_3x3().inverted_safe())
    from_hair = np.repeat(root, 6)

    data = bpy.data.hair_curves.new("针织")
    data.add_curves([len(t)] * rows + [6] * hairs)

    def put(name, kind, field, values):
        layer = data.attributes.get(name) or data.attributes.new(name, kind, "POINT")
        layer.data.foreach_set(field, np.ascontiguousarray(values).ravel())

    whole = np.r_[np.arange(len(lift)), from_hair]
    for k in range(3):
        put(f"v{k}", "INT", "value", tri[whole, k].astype(np.int32))
        put(f"w{k}", "FLOAT", "value", share[whole, k].astype(np.float32))
    zero = np.zeros(len(lift), np.float32)
    # Kept in the thing's own measure: the nodes work there, the object carries the scale.
    own = np.linalg.norm(back, axis=0).mean()
    put("position", "FLOAT_VECTOR", "vector", spots.reshape(-1, 3)[whole].astype(np.float32))
    put("lift", "FLOAT", "value", (lift[whole] * own).astype(np.float32))
    put("run", "FLOAT", "value", (np.r_[run.ravel(), np.zeros(len(away))] * own).astype(np.float32))
    put("beat", "FLOAT", "value", beat[whole].astype(np.float32))
    put("hair", "FLOAT", "value", np.r_[zero, np.ones(len(away), np.float32)])
    put("hair_size", "FLOAT", "value", np.r_[zero, np.full(len(away), 0.02 * mm * own, np.float32)])
    put("away", "FLOAT_VECTOR", "vector", np.r_[np.zeros((len(lift), 3)), away @ back.T].astype(np.float32))

    made = bpy.data.objects.new(f"{v['preset']}·{obj.name}", data)
    ctx.scene.collection.objects.link(made)
    # It moves by its thing, so it hangs from it and has no place of its own.
    made.parent = obj
    mat = material(f"{v['preset']}线", colour, rough)
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = own_colour
    given = {
        "底下": obj,
        "粗": fat * own,
        "捻": fat * own * (46 if plies == 1 else 7.2),
        "纤维": v["fibres"] or fibres,
    }
    given |= {"股": plies, "松散": 0.3, "纤维粗": 0.55 if plies == 1 else 0.085, "料": mat}
    if plies == 2:
        given["纤维粗"] = 0.11
    thick.finish(ctx, obj, made, group(), given, [mat], MARK)
    made[HIGH] = 1.6 * fat / mm  # how high it stands over the thing, mm
    if v["asset"]:
        for thing in (mat, group()):
            thing.asset_mark()
    return made, rows, net.wales, hairs


def _ball(ctx, mm, skin):
    """A ball to show the yarn on, lying where the cursor is."""
    data = bpy.data.meshes.new("材质球")
    net = bmesh.new()
    bmesh.ops.create_icosphere(net, subdivisions=5, radius=45 * mm)
    net.to_mesh(data)
    net.free()
    data.shade_smooth()
    if skin:  # silk is only a veil: its colour is the leg under it
        mat = bpy.data.materials.new("材质球·肤色")
        shader = next(k for k in mat.node_tree.nodes if k.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = (0.80, 0.42, 0.34, 1)
        data.materials.append(mat)
    ball = bpy.data.objects.new("材质球", data)
    ctx.scene.collection.objects.link(ball)
    ball.location = ctx.scene.cursor.location
    ctx.view_layer.update()
    return ball


def _run(ctx, v):
    if v["ball"]:
        if v["remove"]:
            raise ValueError("ball 是新做一颗材质球，不能和 remove 一起用")
        objects = [_ball(ctx, real_size.mm(ctx, 1.0), v["preset"] in ("白丝", "黑丝"))]
    else:
        ctx.view_layer.update()
        objects = thick.toon_ops._targets(ctx, v["objects"], ("MESH",))
    if v["remove"]:
        done = sum(_clear(_mine(o)) for o in objects)
        return Result(True, f"拆掉了 {done} 件", {"removed": done})
    mm, told, names = real_size.mm(ctx, 1.0), [], []
    try:
        for obj in objects:
            old = _mine(obj)
            made, rows, wales, hairs = _knit(ctx, obj, v, mm)
            # Only now: what cannot be knitted leaves the older one as it was.
            _clear(old)
            names.append(made.name)
            told.append(f"{made.name}：{rows} 行，每行 {wales} 针，飞毛 {hairs} 根")
    except Exception:
        if v["ball"]:
            data = objects[0].data
            bpy.data.objects.remove(objects[0])
            bpy.data.meshes.remove(data)
        raise
    return Result(True, "；".join(told) + real_size.note(ctx, objects), {"objects": names})


REGISTRY.add(
    Operation(
        id="lookdev.knit",
        label="针织",
        description="用真的线一针一针织出来：白丝、黑丝、棉袜、毛衣，近看能看到每一根纤维。绑在底下的网格上，"
        "网格动它跟着动；粗细、捻度、几根纤维织完还能在修改器上调。ball 做一颗材质球。"
        "出图前用 lookdev.showcase 打光",
        params=(
            Param("objects", "str", "筒状的网格：袜子、袖子；留空为选中的", default=""),
            Param("preset", "enum", "哪种", default="白丝", choices=tuple(LOOPS)),
            Param("loop", "float", "一针多宽，毫米；0 按这种自己的", default=0.0, min=0.0, max=1000.0),
            Param("thick", "float", "线的半径，毫米；0 按这种自己的", default=0.0, min=0.0, max=100.0),
            Param("fibres", "int", "一根线几根纤维；0 按这种自己的", default=0, min=0, max=200),
            Param("fuzz", "float", "飞毛多少，倍数；0 没有", default=1.0, min=0.0, max=20.0),
            Param("color", "str", "颜色 #RRGGBB；留空按这种自己的", default=""),
            Param("ball", "bool", "不织 objects，做一颗材质球来看", default=False),
            Param("asset", "bool", "把线的材质和节点标成资产，资产浏览器里能拖到别处用", default=False),
            Param("seed", "int", "换一种样子", default=1, min=0, max=100000),
            Param("remove", "bool", "拆掉", default=False),
        ),
        run=_run,
    )
)
