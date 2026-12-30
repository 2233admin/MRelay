# SPDX-License-Identifier: GPL-3.0-only
"""Wet footprints: what a wet foot leaves on dry, level ground, and how it dries.

The feet are followed through the frames once. Where cloth or skin comes down on the ground, some of its water
goes over: the wetter it is and the longer it stands, the more, and the foot has that much less for the next
step. So the prints get paler from step to step by themselves. A film of water dries at the same speed
everywhere, which is why a print goes from its thin rim inwards. Kept is only when each place gets wet and how
wet, so the frames can be shown in any order. The prints lie on the ground as a thin sheet of their own; the
ground and its material stay as they are.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, snow_field, stocking, thick, toon_nodes, toon_ops

MARK, GROUP, VERSION = "mrelay_wet_prints", "MRelay 湿脚印", 1
FILM = "mrelay_print"  # how much water stands there now; 1 is a full print
TAKES = 0.15  # seconds until the ground has most of what it can get
LONG_AGO = -1e5  # frames
HOLDS = 2.5  # a soaked sole has water for so many full prints


class Sole:
    """What comes down on the ground: a stocking on a leg, or the thing itself."""

    def __init__(self, obj, sock, mm, wet):
        self.obj = obj
        mesh = (sock or obj).data
        if sock:
            count = len(mesh.vertices)
            self.corners = np.empty((3, count), dtype=np.int32)
            self.weights = np.empty((3, count), dtype=np.float32)
            self.lift = np.empty(count, dtype=np.float32)
            for k in range(3):
                mesh.attributes[f"v{k}"].data.foreach_get("value", self.corners[k])
                mesh.attributes[f"w{k}"].data.foreach_get("value", self.weights[k])
            mesh.attributes["lift"].data.foreach_get("value", self.lift)
            mesh.calc_loop_triangles()
            tris = np.empty(3 * len(mesh.loop_triangles), dtype=np.int64)
            mesh.loop_triangles.foreach_get("vertices", tris)
            self.tris = tris.reshape(-1, 3)
        else:
            self.corners, self.tris = None, None
        self.when = None
        if sock and mesh.attributes.get("damp_most"):
            self.when = np.empty((3, len(mesh.vertices)), dtype=np.float32)
            for k, name in enumerate(("damp_from", "damp_till", "damp_most")):
                mesh.attributes[name].data.foreach_get("value", self.when[k])
        self.wet, self.lost, self.size = wet, None, None

    def shape(self, deps):
        points, tris = snow_field._shape(self.obj, deps)
        if self.corners is not None:
            points = np.einsum("kn,knj->nj", self.weights, points[self.corners])
            points[:, 2] -= self.lift
            tris = self.tris
        if self.lost is None:
            self.lost = np.zeros(len(points))
            a, b, c = (points[tris[:, k]] for k in range(3))
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
            self.size = np.maximum(sum(np.bincount(tris[:, k], area, len(points)) for k in range(3)), 1e-12)
        elif len(self.lost) != len(points):
            raise ValueError(f"{self.obj.name} 的点数会变，算不了脚印")
        return points, tris

    def water(self, frame):
        if self.when is None:
            has = np.full(len(self.lost), self.wet)
        else:
            begin, till, most = self.when
            x = np.clip((frame - begin) / np.maximum(till - begin, 1e-3), 0, 1)
            has = np.maximum(most * x * x * (3 - 2 * x), self.wet)
        return np.maximum(has - self.lost, 0)


class Ground:
    def __init__(self, low, high, cell, level):
        self.low, self.cell, self.level = np.array(low), cell, level
        self.count = np.maximum(np.ceil((np.array(high) - low) / cell).astype(int) + 1, 4)
        shape = tuple(self.count[::-1])
        self.film, self.free = np.zeros(shape), np.ones(shape, dtype=bool)
        self.first, self.last = np.full(shape, 1e9), np.full(shape, 1e9)

    def cover(self, tree):
        """No prints where something, such as snow, already lies on the ground."""
        for y, x in np.ndindex(self.free.shape):
            at = self.low + np.array([x, y]) * self.cell
            hit = tree.ray_cast(Vector((*at, self.level + 1e4 * self.cell)), Vector((0, 0, -1)))[0]
            self.free[y, x] = hit is None or hit.z <= self.level + 0.1 * self.cell

    def tread(self, points, tris, has, soft, share, frame):
        """One moment of contact. Gives back how much film each point of the sole gave, times its area."""
        gone = np.zeros(len(points))
        z = points[:, 2] - self.level
        near = np.flatnonzero(z[tris].min(axis=1) < soft)
        if not len(near):
            return gone
        some = tris[near]
        # Only the cells about the corners that are near are looked at, and those inside large triangles.
        at = np.rint((points[np.unique(some)][:, :2] - self.low) / self.cell).astype(int)
        seen = np.zeros_like(self.free)
        wide = 2
        for dy in range(-wide, wide + 1):
            for dx in range(-wide, wide + 1):
                x, y = at[:, 0] + dx, at[:, 1] + dy
                ok = (x >= 0) & (y >= 0) & (x < self.count[0]) & (y < self.count[1])
                seen[y[ok], x[ok]] = True
        flat = (points[some][:, :, :2] - self.low) / self.cell
        a = np.maximum(np.floor(flat.min(axis=1)).astype(int), 0)
        b = np.minimum(np.ceil(flat.max(axis=1)).astype(int), self.count - 1)
        for (x0, y0), (x1, y1) in zip(a, b, strict=True):
            if max(x1 - x0, y1 - y0) > 2 * wide:
                seen[y0 : y1 + 1, x0 : x1 + 1] = True
        tree = snow_field._tree(points, some)
        up, below = Vector((0, 0, 1)), self.level - 1e3 * soft
        cells, corners, press = [], [], []
        for y, x in np.argwhere(seen & self.free).tolist():
            spot = (self.low[0] + x * self.cell, self.low[1] + y * self.cell)
            hit, _, tri, _ = tree.ray_cast(Vector((*spot, below)), up)
            if hit is not None and (gap := hit.z - self.level) < soft:
                cells.append((y, x))
                corners.append(some[tri])
                press.append(min(2.5 * (1 - gap / soft), 1.0))  # flesh gives way: the edge presses less
        if not cells:
            return gone
        (y, x), corners = np.array(cells).T, np.array(corners)
        flow = share * np.maximum(has[corners].mean(axis=1) * np.array(press) - self.film[y, x], 0)
        some = flow > 1e-5
        y, x, corners, flow = y[some], x[some], corners[some], flow[some]
        self.film[y, x] += flow
        self.first[y, x] = np.minimum(self.first[y, x], frame - 1)
        self.last[y, x] = frame
        for k in range(3):
            gone += np.bincount(corners[:, k], flow * self.cell**2 / 3, len(points))
        return gone


def group():
    """How much of each print is there at the frame of the scene."""
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "几帧干", "NodeSocketFloat", default=1440.0, low=0.001, high=1e9)
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math

    def own(name):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]

    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    much = m("MULTIPLY", own("most"), t.step(frame, own("from"), own("till")))
    age = m("MAXIMUM", m("SUBTRACT", frame, own("till")), 0.0)
    much = m("MAXIMUM", m("SUBTRACT", much, m("DIVIDE", age, i["几帧干"])), 0.0)
    given = {"Geometry": i["Geometry"], "Name": FILM, "Value": much}
    body = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    t.node("NodeGroupOutput", {0: body})
    return tree


def material(mm, dark):
    """Water over whatever lies below: lets it through darker, and shines."""
    mat = bpy.data.materials.new("湿脚印")
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    m = t.math
    much = t.node("ShaderNodeAttribute", attribute_name=FILM).outputs["Factor"]
    at = t.vec("SCALE", t.node("ShaderNodeTexCoord").outputs["Object"], 1 / mm)
    rag = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.16, "Detail": 4.0}).outputs["Factor"]
    # A thin film draws together in patches; a thick one closes.
    there = m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), 0.5, much)
    there = m("MULTIPLY", t.step(there, 0.1, 0.24), t.step(much, 0.01, 0.06))
    soaked = m("MULTIPLY", there, m("MULTIPLY_ADD", t.step(much, 0.0, 0.7), 0.6, 0.4))
    through = t.mix(soaked, (1, 1, 1, 1), (*(1 - dark * k for k in (0.92, 0.97, 1.0)), 1))
    wave = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.09, "Detail": 2.0}).outputs["Factor"]
    high = m("MULTIPLY_ADD", there, 0.5, m("MULTIPLY", wave, 0.6))
    bump = t.node("ShaderNodeBump", {"Height": high, "Distance": 0.25 * mm}).outputs[0]
    film = m("MULTIPLY", t.node("ShaderNodeFresnel", {"IOR": 1.33, "Normal": bump}).outputs[0], there)
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.09, "Normal": bump}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent", {0: through}).outputs[0]
    t.node(
        "ShaderNodeOutputMaterial",
        {0: t.node("ShaderNodeMixShader", {0: film, 1: clear, 2: shine}).outputs[0]},
    )
    mat.surface_render_method, mat.use_transparency_overlap = "BLENDED", False
    mat.use_transparent_shadow = True
    return mat


def _clear(names):
    gone = [o for o in bpy.data.objects if MARK in o and set(names) & set(o[MARK].split("\n"))]
    for old in gone:
        mesh, mats = old.data, [k for k in old.data.materials if k]
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(mesh)
        for mat in mats:
            if not mat.users:
                bpy.data.materials.remove(mat)
    return len(gone)


def _soles(things, mm, wet):
    out = []
    for obj in things:
        socks = [o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name]
        out += [Sole(obj, sock, mm, wet) for sock in socks] or [Sole(obj, None, mm, wet)]
    return out


def _run(ctx, v):
    ctx.view_layer.update()
    things = toon_ops._targets(ctx, v["objects"], ("MESH",))
    names = [o.name for o in things]
    removed = _clear(names)
    if v["remove"]:
        return Result(True, "湿脚印擦掉了", {"removed": removed})
    mm, scene = real_size.mm(ctx, 1.0), ctx.scene
    soles = _soles(things, mm, v["wet"])
    if not v["wet"] and all(s.when is None for s in soles):
        raise ValueError("脚是干的：先用 lookdev.snow_field 的 melt 让雪化了弄湿丝袜，或者把 wet 调大")
    fps = scene.render.fps / scene.render.fps_base
    soft, cell, level = v["soft"] * mm, v["fine"] * mm, v["ground"]
    still = not any(snow_field._moves(o) for o in things)
    frames = [scene.frame_current] if still else list(range(scene.frame_start, scene.frame_end + 1))
    share = 1.0 if still else 1 - np.exp(-1 / fps / TAKES)
    # Asked before the nodes are switched off that give the snow its height.
    snowy = [
        snow_field._shape(o, ctx.evaluated_depsgraph_get())
        for o in bpy.data.objects
        if snow_field.MARK in o and "from0" in o.data.attributes
    ]
    with snow_field._only(ctx, things):
        low, high = snow_field._reach(ctx, things, level + soft + 2 * mm, still)
        ground = Ground(low - 6 * cell, high + 6 * cell, cell, level)
        if ground.film.size > 3e6:
            raise ValueError(f"地面要 {ground.film.size / 1e4:.0f} 万格，太多：把 fine 调大")
        for points, tris in snowy:
            ground.cover(BVHTree.FromPolygons(points.tolist(), tris.tolist()))
        for frame in frames:
            if not still:
                scene.frame_set(frame)
            deps = ctx.evaluated_depsgraph_get()
            for sole in soles:
                points, tris = sole.shape(deps)
                gone = ground.tread(points, tris, sole.water(frame), soft, share, frame)
                sole.lost += gone / sole.size / HOLDS
    film = snow_field._blur(ground.film, 1.2 * mm / cell)
    wet = film > 0.01
    if not wet.any():
        raise ValueError("没有湿的地方踩到干地面：检查 ground，或者看看走上干地面的时候袜子湿了没有")
    # A rim that the water crept into got wet with its nearest neighbour.
    first, last = ground.first, np.where(ground.last > 1e8, -1e9, ground.last)
    for _ in range(int(np.ceil(4 * mm / cell))):
        for axis in (0, 1):
            for step in (-1, 1):
                first = np.minimum(first, np.roll(first, step, axis))
                near = np.roll(last, step, axis)
                last = np.where(ground.film > 1e-5, last, np.maximum(last, near))
    y, x = np.nonzero(wet[:-1, :-1] | wet[1:, :-1] | wet[:-1, 1:] | wet[1:, 1:])
    nx = ground.count[0]
    faces = np.stack([y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x], axis=1)
    used, faces = np.unique(faces, return_inverse=True)
    rows, cols = np.divmod(used, nx)
    places = np.stack(
        [
            ground.low[0] + cols * cell,
            ground.low[1] + rows * cell,
            np.full(len(used), level + v["lift"] * mm),
        ],
        axis=1,
    )
    mesh = bpy.data.meshes.new("湿脚印")
    mesh.from_pydata(places.tolist(), [], faces.reshape(-1, 4).tolist())
    mesh.shade_smooth()
    # Long ago, but nothing against the time that a print takes which does not dry.
    begins = LONG_AGO if still else first[rows, cols]
    till = LONG_AGO + 1 if still else last[rows, cols]
    for name, value in (("most", film[rows, cols]), ("from", begins), ("till", till)):
        data = mesh.attributes.new(name, "FLOAT", "POINT").data
        data.foreach_set("value", np.broadcast_to(value, len(used)).astype(np.float32))
    mesh.materials.append(material(mm, v["dark"]))
    made = bpy.data.objects.new("湿脚印", mesh)
    made[MARK] = "\n".join(names)
    made.visible_shadow = False
    scene.collection.objects.link(made)
    dries = 1e9 if still or not v["dry"] else v["dry"] * fps
    thick_mod = made.modifiers.new("湿脚印", "NODES")
    thick_mod.node_group = group()
    item = next(k for k in thick_mod.node_group.interface.items_tree if k.name == "几帧干")
    getattr(thick_mod.properties.inputs, item.identifier).value = dries
    ctx.view_layer.update()
    area = float(film.sum()) * v["fine"] ** 2 / 100
    said = f"湿脚印一共 {area:.0f} 平方厘米，最湿 {film.max():.2f}{real_size.note(ctx, things)}"
    return Result(True, said, {"object": made.name, "wettest": float(film.max())})


REGISTRY.add(
    Operation(
        id="lookdev.wet_prints",
        label="湿脚印",
        description="湿的脚踩到干地面，留下湿脚印：越走越淡，从边上往里干掉。踩过雪、雪化了弄湿的丝袜直接用；"
        "光脚或鞋把 wet 调大。照动画算一遍，之后时间轴随便拖。只管平的地面，地面自己的材质不动",
        params=(
            Param("objects", "str", "谁的脚，逗号分隔；留空为选中的", default=""),
            Param("ground", "float", "地面多高，场景单位", default=0.0),
            Param(
                "wet",
                "float",
                "一开始就有多湿，0 到 1；0 只算雪化出来的水，1 像刚洗完澡",
                default=0.0,
                min=0.0,
                max=1.0,
            ),
            Param("dry", "float", "一个湿透的脚印多少秒干掉；0 不会干", default=60.0, min=0.0, max=1e6),
            Param("dark", "float", "湿的地方变深几分：木头、水泥深，瓷砖浅", default=0.5, min=0.0, max=1.0),
            Param("soft", "float", "脚底踩下去压平多少，毫米", default=6.0, min=0.1, max=100.0),
            Param("fine", "float", "一格多少毫米，越小越细越慢", default=2.0, min=0.2, max=100.0),
            Param(
                "lift", "float", "水膜离地面多高，毫米；和地面闪在一起时调大", default=0.3, min=0.0, max=10.0
            ),
            *thick._REST[-1:],
        ),
        run=_run,
    )
)
