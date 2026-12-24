"""素体补排：在手腕、肘、膝、脚踝、脖子、手指上切环，外形不变。再在同一张极限曲面上修手和脖子，最后修头的侧面。

从 #59 的 doll.blend 开始（提交 d206da4），现在的 doll.blend 就是这里的结果：
blender -b 原来的doll.blend --python research/q-face/loops.py -- loops 输出.blend    只补排
blender -b 原来的doll.blend --python research/q-face/loops.py -- form 输出.blend     补排加修形
"""

import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ARM = lambda m: m.x > 0.5 and m.z > 3.7  # noqa: E731
LEG = lambda m: m.x > 0 and m.z < 2.3  # noqa: E731
NECK = lambda m: m.x < 0.35 and m.z > 4.2  # noqa: E731
# axis, a height the ring of edges passes, where on those edges the new loops go
CUTS = [
    (ARM, 0, 1.160, (0.5,)), (ARM, 0, 1.210, (0.5,)), (ARM, 0, 1.290, (0.5,)), (ARM, 0, 1.400, (0.5,)),  # elbow
    (ARM, 0, 1.740, (0.4, 0.7)), (ARM, 0, 1.815, (0.33, 0.67)), (ARM, 0, 1.865, (0.5,)), (ARM, 0, 1.920, (0.33, 0.67)),  # wrist
    (LEG, 2, 1.480, (0.33, 0.67)),  # knee
    (LEG, 2, 0.295, (0.5,)), (LEG, 2, 0.355, (0.5,)), (LEG, 2, 0.430, (0.5,)),  # ankle
    (NECK, 2, 4.270, (0.5,)), (NECK, 2, 4.400, (0.17, 0.33, 0.5, 0.67, 0.83)), (NECK, 2, 4.600, (0.33, 0.67)),
]  # fmt: skip


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def coords(data):
    p = np.empty(len(data) * 3)
    data.foreach_get("co", p)
    return p.reshape(-1, 3)


# --- cutting -----------------------------------------------------------------------------------------------------


def ring_of(edge):
    """Edges side by side across quads: what the loop cut tool selects."""
    out = [edge]
    for face in edge.link_faces:
        f, e = face, edge
        while f and len(f.edges) == 4:
            around = list(f.edges)
            e = around[(around.index(e) + 2) % 4]
            if e in out:
                break
            out.append(e)
            f = next((g for g in e.link_faces if g is not f), None)
    return out


def cut(bm, edge, along, at):
    """Loop cut through `edge`, each new loop slid to its share of the way in the direction `along`."""
    ring = ring_of(edge)
    ends, todo = {}, [(edge, None)]
    # carry the direction from edge to edge, so that every edge knows its near end
    first = sorted(edge.verts, key=lambda v: v.co @ along)
    ends[edge] = first
    while todo:
        e, _ = todo.pop()
        low = ends[e][0]
        for f in e.link_faces:
            around = list(f.edges)
            o = around[(around.index(e) + 2) % 4]
            if o in ends or o not in ring:
                continue
            near = next(v for v in o.verts if any(k.other_vert(low) is v for k in low.link_edges))
            ends[o] = [near, o.other_vert(near)]
            todo.append((o, None))
    rows = [(a.co.copy(), b.co.copy()) for a, b in ends.values()]
    made = bmesh.ops.subdivide_edges(bm, edges=ring, cuts=len(at), use_grid_fill=True)
    new = [v for v in made["geom_inner"] if isinstance(v, bmesh.types.BMVert)]
    for v in new:
        share = []
        for a, b in rows:
            t = (v.co - a) @ (b - a) / (b - a).length_squared
            share.append(((a + (b - a) * t - v.co).length, t, a, b))
        _, t, a, b = min(share, key=lambda s: s[0])
        v.co = a + (b - a) * at[round(t * (len(at) + 1)) - 1]
    return new


def through(bm, where, axis, v):
    """The edge that runs most directly through a height."""
    rows = [
        e
        for e in bm.edges
        if (e.verts[0].co[axis] - v) * (e.verts[1].co[axis] - v) < 0 and where((e.verts[0].co + e.verts[1].co) / 2)
    ]
    return max(rows, key=lambda e: abs(e.verts[0].co[axis] - e.verts[1].co[axis]) / e.calc_length())


# Fingers as form.py made them: root, direction, across, up, length; thumb last.
GROW = 1.1
RIM, INSIDE, TIP = 1, 2, 3  # points of a fingertip: edge of the cap, ring inside it, middle


def digits(mid):
    def out(p):
        return np.array([1.89 + (p[0] - 1.89) * GROW, p[1] * GROW, 3.99 + (p[2] - 3.99) * GROW])

    x0, z0 = mid[0], mid[2] - 0.004
    rows = []
    for n, (root, length, spread) in enumerate(((-0.105, 0.235, -7), (-0.035, 0.262, -1.5), (0.035, 0.245, 4), (0.102, 0.192, 10))):  # fmt: skip
        a = np.radians(spread)
        rows.append((out((x0 + 0.262, root, z0 + 0.006 - 0.004 * abs(n - 1))), np.array([np.cos(a), np.sin(a), 0]),
                     np.array([-np.sin(a), np.cos(a), 0]), np.array([0, 0, 1.0]), length * GROW))  # fmt: skip
    axis = np.array([0.76, -0.62, -0.20])
    axis /= np.linalg.norm(axis)
    across = np.array([0.63, 0.77, 0.0]) / np.hypot(0.63, 0.77)
    lift = np.cross(axis, across)
    lift *= np.sign(lift[2])
    across = across - axis * (across @ axis)
    rows.append((out((x0 + 0.095, -0.090, z0 - 0.006)), axis, across / np.linalg.norm(across), lift, 0.225 * GROW))
    return rows


JOINTS = (0.13, 0.36, 0.43, 0.50, 0.65, 0.71, 0.77, 0.90)
THUMB = (0.22, 0.36, 0.43, 0.50, 0.66, 0.73, 0.80, 0.91)


def fingers(bm, frames):
    """Three more loops on every finger, and a round cap. No nails: the look is cel, the hand is summed up."""
    part = bm.verts.layers.int.new("part")
    for n, (root, axis, _across, up, length) in enumerate(frames):
        joints = THUMB if n == 4 else JOINTS
        droop = 0.02 if n == 4 else 0.10
        axis, up = Vector(axis), Vector(up)

        def spot(t, root=root, axis=axis, up=up, length=length, droop=droop):
            return Vector(root) + axis * length * t - up * droop * t * t * length

        def nearest(t, away=0.045, axis=axis, spot=spot):
            c = spot(t)
            rows = [
                e
                for e in bm.edges
                if ((e.verts[0].co - c) @ axis) * ((e.verts[1].co - c) @ axis) < 0
                and all(((v.co - c) - axis * ((v.co - c) @ axis)).length < away for v in e.verts)
            ]
            return max(rows, key=lambda e: abs((e.verts[0].co - e.verts[1].co) @ axis) / e.calc_length())

        for low, high in ((0, 1), (3, 4), (6, 7)):
            cut(bm, nearest((joints[low] + joints[high]) / 2), axis, (0.5,))
        tip = min(bm.verts, key=lambda v: (v.co - spot(0.985)).length)
        cap = list(tip.link_faces)
        assert len(cap) == 4 and len(tip.link_edges) == 4
        bmesh.ops.inset_region(bm, faces=cap, thickness=0.010, use_even_offset=True)
        inside = {v for f in cap for v in f.verts} - {tip}
        rim = {v for i in inside for f in i.link_faces if f not in cap for v in f.verts} - inside
        assert len(inside) == len(rim) == 8
        for group, mark in ((inside, INSIDE), (rim, RIM), ({tip}, TIP)):
            for v in group:
                v[part] = mark


# Left foot seen from above. Where the front of the foot meets the toes, inner side first: x, y at the sole and above it.
ROOTS = [(0.130, -0.515), (0.222, -0.545), (0.280, -0.545), (0.334, -0.529), (0.385, -0.500), (0.433, -0.456)]
INSTEP = [(0.146, -0.385), (0.222, -0.440), (0.277, -0.446), (0.328, -0.436), (0.374, -0.404), (0.415, -0.348)]
TOES = [(0.092, 0.02), (0.072, 0.0), (0.065, -0.01), (0.059, -0.05), (0.054, -0.12)]  # length, lean
OLD = [(0.114, -0.362), (0.156, -0.495), (0.217, -0.584), (0.290, -0.616), (0.363, -0.584), (0.424, -0.495)]


def toes(half):
    """Five short round toes, one from each quad across the front of the foot. Returns the new half cage."""
    p = half.p.copy()
    n = len(p)
    at = lambda x, y, z, wide=0.02: min(  # noqa: E731
        range(n), key=lambda i: np.linalg.norm(half.p[i] - (x, y, z)) + 9 * (abs(half.p[i, 2] - z) > wide)
    )
    low, high = ([at(x, y, z) for x, y in OLD] for z in (0.05, 0.13))
    over = [at(x, y, 0.19) for x, y in ((0.133, -0.290), (0.170, -0.401), (0.225, -0.476), (0.290, -0.502), (0.355, -0.476), (0.410, -0.401))]  # fmt: skip
    sole = [at(x, y, 0.0) for x, y in ((0.124, -0.354), (0.163, -0.479), (0.221, -0.563), (0.290, -0.593), (0.359, -0.563), (0.417, -0.479))]  # fmt: skip
    assert len({*low, *high, *over, *sole}) == 24
    for ids, line, back in ((low, ROOTS, 0.0), (high, ROOTS, 0.012), (over, INSTEP, 0.0), (sole, ROOTS, 0.030)):
        p[ids, :2] = np.array(line) + [0, back]
    p[high, 2] = [0.150, 0.146, 0.142, 0.136, 0.130, 0.122]
    p[over, 2] += [0.035, 0.040, 0.038, 0.030, 0.022, 0.012]
    p[low, 2] = 0.034
    bm = bmesh.new()
    v = [bm.verts.new(q) for q in p]
    for f in half.faces:
        bm.faces.new([v[i] for i in f])
    bm.faces.index_update()
    for k, (length, lean) in enumerate(TOES):
        corner = [v[low[k]], v[low[k + 1]], v[high[k + 1]], v[high[k]]]
        face = bm.faces.get(corner)
        wide = (corner[1].co - corner[0].co).length / 2
        middle = face.calc_center_median()
        middle.z = 0.076
        ahead = Vector((lean, -1, 0)).normalized()
        across = Vector((-ahead.y, ahead.x, 0))
        tall = 0.050 if k == 0 else 0.042
        order = [face.verts[:].index(c) for c in corner]
        # share of the length, width, height, how high the middle lies
        for t, w, h, z in ((0.0, 0.97, 1.0, 0.080), (0.42, 1.0, 1.0, 0.068), (0.82, 1.04, 1.02, 0.055), (1.0, 0.70, 0.66, 0.050)):  # fmt: skip
            face = bmesh.ops.extrude_discrete_faces(bm, faces=[face])["faces"][0]
            c = middle + ahead * length * t
            for i, (a, b) in zip(order, ((-1, -1), (1, -1), (1, 1), (-1, 1)), strict=True):
                q = c + across * a * wide * w
                q.z = z + b * tall * h
                face.verts[i].co = q
    bm.verts.index_update()
    out = Half(np.array([q.co[:] for q in bm.verts]), [[q.index for q in f.verts] for f in bm.faces])
    bm.free()
    assert np.allclose(out.p[:n], p) and all(len(f) == 4 for f in out.faces)
    return out


# --- the surface ---------------------------------------------------------------------------------------------------


class Half:
    """A half cage and the limit surface of the whole one."""

    def __init__(self, p, faces):
        self.p, self.faces = p, [tuple(f) for f in faces]
        n = len(p)
        self.middle = np.abs(p[:, 0]) < 1e-6
        beside, across = [[] for _ in range(n)], [[] for _ in range(n)]
        for f in self.faces:
            for i, v in enumerate(f):
                # each edge is met from both faces, so count it as half each time
                beside[v] += [f[i - 1], f[(i + 1) % 4]]
                across[v].append(f[(i + 2) % 4])
        same, turned = np.zeros((n, n)), np.zeros((n, n))
        for v in range(n):
            twice = 2 if self.middle[v] else 1
            k = len(across[v]) * twice
            scale = 1 / (k * (k + 5))
            same[v, v] += k * k * scale
            for j in beside[v]:
                same[v, j] += 2 * scale
                if self.middle[v]:
                    turned[v, j] += 2 * scale
            for j in across[v]:
                same[v, j] += scale
                if self.middle[v]:
                    turned[v, j] += scale
        self.even, self.odd = same + turned, same - turned
        self.odd[self.middle] = 0
        self.odd[self.middle, self.middle] = 1

    def limit(self):
        q = np.c_[self.odd @ self.p[:, 0], self.even @ self.p[:, 1:]]
        q[self.middle, 0] = 0
        return q

    def reach(self, goal):
        """Put the cage where its limit surface passes through `goal` at every point."""
        goal = goal.copy()
        goal[self.middle, 0] = 0
        self.p = np.c_[np.linalg.solve(self.odd, goal[:, 0]), np.linalg.solve(self.even, goal[:, 1:])]
        self.p[self.middle, 0] = 0

    def normals(self, at):
        out = np.zeros_like(at)
        for f in self.faces:
            c = at[list(f)]
            out[list(f)] += np.cross(c[2] - c[0], c[3] - c[1])
        out[self.middle, 0] = 0
        return out / np.linalg.norm(out, axis=1)[:, None]


def dense(p, faces, levels=4):
    """The whole surface, finely divided."""
    mesh = bpy.data.meshes.new("tmp")
    mesh.from_pydata(p.tolist(), [], faces)
    obj = bpy.data.objects.new("tmp", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mirror = obj.modifiers.new("m", "MIRROR")
    mirror.merge_threshold = 1e-5
    smooth = obj.modifiers.new("s", "SUBSURF")
    smooth.levels, smooth.use_limit_surface = levels, True
    graph = bpy.context.evaluated_depsgraph_get()
    done = obj.evaluated_get(graph).data
    out = coords(done.vertices), [tuple(f.vertices) for f in done.polygons]
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    return out


def add_loops(mesh):
    """Returns the half cage with the new loops, on the surface it had before."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for v in bm.verts:  # the middle line had drifted a little off zero
        if abs(v.co.x) < 3e-3:
            v.co.x = 0
    x = coords(mesh.vertices)
    rim = x[(np.abs(x[:, 0] - 1.89) < 0.006) & (x[:, 2] > 3.7)]
    assert len(rim) == 20, "已经补过排了"
    frames = digits([1.89, 0, 3.992])
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.x < -1e-6], context="VERTS")
    bm.verts.index_update()
    before = np.array([v.co[:] for v in bm.verts])
    old = Half(before, [[v.index for v in f.verts] for f in bm.faces])
    points, faces = dense(old.p, old.faces)
    tree = BVHTree.FromPolygons(points.tolist(), faces)
    mark = bm.verts.layers.int.new("old")
    for v in bm.verts:
        v[mark] = v.index + 1
    for where, axis, v, at in CUTS:
        edge = through(bm, where, axis, v)
        cut(bm, edge, Vector([float(i == axis) for i in range(3)]), at)
    fingers(bm, frames)
    bm.verts.index_update()
    known = np.array([v[mark] for v in bm.verts]) - 1
    # subdividing copies the layer to new points, so an old point is one that is still where it was
    seen = set()
    for i, v in enumerate(bm.verts):
        k = known[i]
        if k < 0 or k in seen or np.linalg.norm(before[k] - v.co) > 1e-7:
            known[i] = -1
        else:
            seen.add(k)
    layer = bm.verts.layers.int["part"]
    marks = np.array([v[layer] for v in bm.verts])
    new = Half(np.array([v.co[:] for v in bm.verts]), [[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    assert all(len(f) == 4 for f in new.faces)
    assert (known >= 0).sum() == len(before), ((known >= 0).sum(), len(before))
    goal = new.limit()
    goal[known >= 0] = old.limit()[known[known >= 0]]
    for i in np.flatnonzero(known < 0):
        goal[i] = tree.find_nearest(Vector(goal[i]))[0]
    new.reach(goal)
    now, _ = dense(new.p, new.faces, 3)
    off = np.array([tree.find_nearest(Vector(q))[3] for q in now])
    print(f"补排：半边 {len(before)} → {len(new.p)} 点；外形最大差 {off.max():.4f}，是身高的 {off.max() / 6.84:.3%}")
    return new, frames, marks


def store(mesh, half):
    """The whole body from its half, material and smoothing as before."""
    n = len(half.p)
    twin = np.arange(n)
    twin[~half.middle] = n + np.arange((~half.middle).sum())
    points = np.vstack([half.p, half.p[~half.middle] * [-1, 1, 1]])
    faces = half.faces + [tuple(int(twin[v]) for v in f[::-1]) for f in half.faces]
    mesh.clear_geometry()
    mesh.from_pydata(points.tolist(), [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.update()


def main():
    todo, out = sys.argv[-2:]
    body = bpy.data.objects["Doll.Body"]
    half, frames, marks = add_loops(body.data)
    if todo == "form":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import refine

        half = toes(half)
        marks = np.r_[marks, np.zeros(len(half.p) - len(marks), int)]
        refine.body(half, frames, marks)
    store(body.data, half)
    if todo == "form":
        refine.head(bpy.data.objects["Doll.Head"])
    dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
    bpy.data.libraries.write(out, dolls, fake_user=True, compress=True)


if __name__ == "__main__":
    main()
