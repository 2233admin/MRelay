# SPDX-License-Identifier: GPL-3.0-only
"""Cut, sew and lay a pattern in Blender with the Tailor of ZOZO's Contact Solver.

That add-on (github.com/st-tech/ppf-contact-solver, Apache-2.0) is not shipped here: the user installs it.
From it come the mannequin of its examples, `sew_seam`, `arrange_on`, and the start-pose check.
"""

from __future__ import annotations

import json
from itertools import pairwise

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import cut as cutting
from . import lay, rest, smooth, tape
from .pattern import share

FIGURE = "Figure"
EXAMPLE = "tailor-pencil-skirt"
SHOULDER = (0.165, 1.37)
MANNEQUIN = 1.69
SEAMS = "mrelay_tailor_seams"
BODY = "mrelay_tailor_body"  # the scene knows who wears it
PULL = 4.0  # of the thread: at 1 a sleeve stayed a centimetre off its armhole, at 10 the solver broke off
HELD = 1.0  # a seam of a layer already worn is closed: pulled hard its two sides meet in one point
GAP = 0.0012
FPS = 6  # frames kept; the solver takes 10 ms steps between them whatever this is
BRAKE = 8.0  # per second; a 30 cm skirt swings at 5.7 rad/s
SHRUNK, STRETCHED = 0.5, 1.5  # the solver refuses a start further from the flat piece
LIFTS = [(0, 0), (0.004, 0), (0.008, 0), (0, 0.006), (0, -0.006), (0.014, 0), (0.008, 0.008), (0.02, 0),
         (0, 0.014), (0, -0.014), (0.03, 0), (0.02, 0.014), (0.045, 0), (0, 0.025), (0.06, 0)]  # fmt: skip


def api():
    try:
        from bl_ext.user_default.ppf_contact_solver.ops.api import solver
    except ImportError:
        raise ValueError(
            "没有启用 ZOZO's Contact Solver 插件："
            "从 github.com/st-tech/ppf-contact-solver 的 Releases 下载 Blender 插件并安装"
        ) from None
    return solver


def mannequin(ctx, store, lift):
    """The woman of the add-on's examples, 169 cm, as a plain mesh, her arms raised so that nothing is pinched
    under them. Building an example takes half a minute, so the mesh is kept in `store`."""
    if not store.is_file():
        from bl_ext.user_default.ppf_contact_solver.mcp.decorators import get_handler_registry

        scene, before = ctx.window.scene, set(bpy.data.objects)
        reply = get_handler_registry()["populate_example"]["func"]({"example": EXAMPLE})
        shown = ctx.window.scene
        if reply.get("status") != "success" or "Form" not in shown.objects:
            raise ValueError(f"插件的示例人台没有建出来：{reply.get('message')}")
        form = shown.objects["Form"]
        mesh = bpy.data.meshes.new_from_object(form.evaluated_get(ctx.evaluated_depsgraph_get()))
        mesh.transform(form.matrix_world)
        mesh.materials.clear()
        mesh.name = FIGURE
        ctx.window.scene = scene
        bpy.data.scenes.remove(shown)
        for obj in set(bpy.data.objects) - before:
            bpy.data.objects.remove(obj)
        store.parent.mkdir(parents=True, exist_ok=True)
        bpy.data.libraries.write(str(store), {mesh})
        bpy.data.meshes.remove(mesh)
    with bpy.data.libraries.load(str(store)) as (_, target):
        target.meshes = [FIGURE]
    mesh = target.meshes[0]
    points = np.array([v.co for v in mesh.vertices])
    for side in (1, -1):
        out = points[:, 0] * side
        share = np.clip((out - 0.13) / 0.08, 0, 1)
        share[(points[:, 2] < 1.08) & (out < 0.2)] = 0  # hips and thighs reach as far out as the shoulder
        turn = np.radians(lift) * share * share * (3 - 2 * share)
        x, z = out - SHOULDER[0], points[:, 2] - SHOULDER[1]
        moved = share > 0
        points[moved, 0] = (side * (SHOULDER[0] + x * np.cos(turn) - z * np.sin(turn)))[moved]
        points[moved, 2] = (SHOULDER[1] + x * np.sin(turn) + z * np.cos(turn))[moved]
    mesh.vertices.foreach_set("co", points.astype("f4").ravel())
    mesh.update()
    figure = bpy.data.objects.new(FIGURE, mesh)
    ctx.scene.collection.objects.link(figure)
    return figure


def world(obj):
    return points_of(obj.data, obj.matrix_world)


def triangles(mesh):
    mesh.calc_loop_triangles()
    out = np.empty(len(mesh.loop_triangles) * 3, "i4")
    mesh.loop_triangles.foreach_get("vertices", out)
    return out.reshape(-1, 3)


def points_of(mesh, matrix):
    flat = np.empty(len(mesh.vertices) * 3, "f4")
    mesh.vertices.foreach_get("co", flat)
    m = np.array(matrix)
    return flat.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def flat_of(obj):
    """The place of every vertex on its own flat piece."""
    uv = np.empty((len(obj.data.vertices), 2))
    corners = np.empty(len(obj.data.loops) * 2, "f4")
    obj.data.uv_layers["Pattern"].uv.foreach_get("vector", corners)
    at = np.empty(len(obj.data.loops), "i4")
    obj.data.loops.foreach_get("vertex_index", at)
    uv[at] = corners.reshape(-1, 2)
    return uv - (obj["mrelay_table"], 0)


def guides(points):
    """The axes of a standing figure in metres, arms out: body, neck, legs from the floor up, arms from
    the shoulder on."""
    size = points[:, 2].max() / MANNEQUIN
    neck = points[np.abs(points[:, 2] - 0.845 * points[:, 2].max()) < 0.01 * size]
    middle = float((neck[:, 1].min() + neck[:, 1].max()) / 2)
    out = {"body": [[0, 0, 0], [0, 0, 1]], "neck": [[0, middle, 0], [0, 0, 1]]}
    for side, s in (("L", 1), ("R", -1)):
        leg = [points[(np.abs(points[:, 2] - z * size) < 0.02) & (points[:, 0] * s > 0)] for z in (0.4, 0.62)]
        if len(leg[0]) and len(leg[1]):
            low, high = ((q.min(0) + q.max(0)) / 2 for q in leg)
            along = (high - low) / (high - low)[2]
            out["leg " + side] = [(low - along * low[2]).tolist(), along.tolist()]
        reach = points[points[:, 0] * s > 0.25]
        if not len(reach):
            continue
        tip = reach[np.argmax(reach[:, 0] * s)]
        start = np.array((s * 0.178, 0, 1.369)) * size
        along = (tip - start) * (1, 0, 1)
        along /= np.linalg.norm(along)
        for _ in range(4):
            d = (points - start) @ along
            near = (points[:, 0] * s > 0.17) & (
                np.linalg.norm(points - start - d[:, None] * along, axis=1) < 0.09
            )
            p, q = (points[(d > a) & (d < a + 0.04) & near].mean(0) for a in (0.10, 0.26))
            along = (q - p) / np.linalg.norm(q - p)
            start = p - along * 0.12
        out["arm " + side] = [start.tolist(), along.tolist()]
    return out


def _tree(points, faces):
    return BVHTree.FromPolygons([tuple(p) for p in points], [tuple(map(int, f)) for f in faces])


def crossings(tree, faces, other=None):
    """Pairs of faces that cut through each other; within one mesh, neighbours do not count."""
    if other is None:
        own = [set(map(int, f)) for f in faces]
        return [(a, b) for a, b in tree.overlap(tree) if a < b and not own[a] & own[b]]
    return tree.overlap(other)


class Piece:
    def __init__(self, name, edges, lines, h, at=None):
        self.name, self.obj, self.at = name, None, at or {}
        self.uv, self.tri, self.runs = cutting.mesh(edges, lines, h, at)

    def make(self, ctx, points, table, flip):
        """The object where it starts; its UV map "Pattern" is the flat piece in metres, moved by `table`."""
        mesh = bpy.data.meshes.new(self.name)
        tri = self.tri[:, ::-1] if flip else self.tri
        mesh.from_pydata(points.tolist(), [], tri.tolist())
        mesh.shade_smooth()
        self.obj = bpy.data.objects.new(self.name, mesh)
        ctx.scene.collection.objects.link(self.obj)
        self.obj["mrelay_table"] = float(table)
        self.obj["mrelay_runs"] = json.dumps({k: [int(v) for v in run] for k, run in self.runs.items()})
        self.obj["mrelay_at"] = json.dumps(self.at)
        layer = mesh.uv_layers.new(name="Pattern")
        layer.uv.foreach_set("vector", np.add(self.uv, (table, 0))[tri.ravel()].astype("f4").ravel())


def edge_run(name, edge, a=0.0, b=1.0):
    """The vertices along an edge of a piece that is in the scene."""
    obj = bpy.data.objects[name]
    at = json.loads(obj.get("mrelay_at", "{}")).get(edge)
    return share(json.loads(obj["mrelay_runs"])[edge], a, b, bool(obj.get("mrelay_mirrored")), at)


def _eased(points, tri, faces, wide=1):
    """The points with the creases at these triangles, and `wide` rows around them, half evened out."""
    ends = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    ends = np.unique(np.vstack([ends, ends[:, ::-1]]), axis=0)
    count = np.bincount(ends[:, 0], minlength=len(points))
    bad = np.zeros(len(points), bool)
    bad[tri[faces].ravel()] = True
    for _ in range(wide):
        bad[ends[bad[ends[:, 0]], 1]] = True
    even = np.c_[[np.bincount(ends[:, 0], points[ends[:, 1], k]) / count for k in range(3)]].T
    return np.where(bad[:, None], (points + even) / 2, points)


def _stretched_back(points, uv, tri, low=0.62, high=1.35, rounds=40):
    """Faces stretched or pressed too far from their shape on the flat piece are brought back; the rest stays.
    By the face and not by its edges: a sliver can be far too wide while all three are nearly right."""
    flat = np.stack([uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]], 2)
    good = np.abs(np.linalg.det(flat)) > 1e-12
    tri, back = tri[good], np.linalg.inv(flat[good])
    points = points.copy()
    for _ in range(rounds):
        p = points[tri]
        now = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], 2)
        turn, long, way = np.linalg.svd(now @ back, full_matrices=False)
        want = np.clip(long, low, high)
        off = np.flatnonzero(np.abs(want - long).max(1) > 0.01)
        if not len(off):
            break
        new = (turn[off] * want[off][:, None]) @ way[off] @ flat[good][off]
        shape = np.stack([np.zeros((len(off), 3)), new[..., 0], new[..., 1]], 1)
        by = shape - shape.mean(1, keepdims=True) - (p[off] - p[off].mean(1, keepdims=True))
        push, count = np.zeros_like(points), np.zeros(len(points))
        np.add.at(push, tri[off], by)
        np.add.at(count, tri[off], 1)
        points += push / np.maximum(count, 1)[:, None] * 1.2
    return points


def _lifted(work, hit, by=0.0015):
    """Of two pieces that hang already the outer one is lifted off the other where they touch, and a little
    around it: evened out, a collar would sink into its stand."""
    tree = _tree(world(work.figure), [f.vertices for f in work.figure.data.polygons])
    both = []
    for name, faces in zip((hit["a"], hit["b"]), np.array(hit["triangles"]).T, strict=True):
        obj = work.pieces[name].obj
        points, tri = world(obj), triangles(obj.data)
        spot = points[np.unique(tri[faces])]
        both.append((np.mean([tree.find_nearest(p)[3] for p in spot]), obj, points, spot))
    _, obj, points, spot = max(both, key=lambda b: b[0])
    far = np.linalg.norm(points[:, None] - spot[None], axis=2).min(1)
    for k in np.flatnonzero(far < 0.03):
        points[k] += np.array(tree.find_nearest(points[k])[1]) * by * (1 - far[k] / 0.03)
    obj.data.vertices.foreach_set("co", points.astype("f4").ravel())
    obj.data.update()


def _uncrease(work, rounds=16):
    """Fine triangles cut the corner of a sharp coarse fold and may so pass each other, or come out far too
    short. The solver's own check names the triangles; only those places are eased."""
    worn = set(work.drape.hung) if work.drape is not None else set()
    for turn in range(rounds):
        found = work.api.check_start_pose()
        faces = {off["object"]: set() for off in found.get("off_pattern") or []}
        skin = set()  # cloth in the body is not smoothed, that would sink it deeper, but pushed out
        for hit in found.get("crossing") or []:
            if work.figure.name in (hit["a"], hit["b"]):
                skin |= {hit["a"], hit["b"]} & set(work.pieces)
                continue
            if hit["a"] != hit["b"] and {hit["a"], hit["b"]} <= worn:
                _lifted(work, hit)
                continue
            for one, two in hit.get("triangles") or []:
                faces.setdefault(hit["a"], set()).add(one)
                faces.setdefault(hit["b"], set()).add(two)
        faces = {name: sorted(f) for name, f in faces.items() if name in work.pieces}
        if not found.get("crossing") and not faces:
            break
        for name in skin:
            piece = work.pieces[name]
            points, tri = world(piece.obj), triangles(piece.obj.data)
            points = outside(points, tri, work.figure, off=0.0015 + 0.0005 * turn)
            piece.obj.data.vertices.foreach_set("co", points.astype("f4").ravel())
            piece.obj.data.update()
        for name, hit in faces.items():
            piece = work.pieces[name]
            mesh = piece.obj.data
            points, tri = points_of(mesh, piece.obj.matrix_world), triangles(mesh)
            for _ in range(3 if hit else 0):
                points = _eased(points, tri, hit, 1 + turn // 2)
            points = _stretched_back(points, piece.uv, tri)
            mesh.vertices.foreach_set("co", points.astype("f4").ravel())
            mesh.update()
        bpy.context.view_layer.update()


class Drape:
    """How the pieces on screen hang, read by the place on the flat piece: any other mesh cut from the same
    outline can be laid exactly there."""

    def __init__(self, objects):
        self.hung, self.cell, self.open = {}, {}, 3.0
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in objects:
            flat = flat_of(obj)
            shown = obj.evaluated_get(graph)
            points = points_of(shown.data, obj.matrix_world)
            tri = triangles(obj.data)
            if len(points) != len(flat):
                raise ValueError(f"{obj.name} 被别的修改器改了点数，先去掉")
            a, b, c = (flat[tri[:, k]] for k in range(3))
            e, f = b - a, c - a
            turned = float((e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum()) < 0
            tree = _tree(np.c_[flat, np.zeros(len(flat))], tri)
            self.cell[obj.name] = float(np.median(np.linalg.norm(e, axis=1)))
            self.hung[obj.name] = (tree, flat, points, tri, turned)

    def lay(self, name, uv):
        """The points of a finer piece on the coarser cloth, and whether its triangles are turned over."""
        tree, flat, points, tri, turned = self.hung[name]
        out = np.empty((len(uv), 3))
        for k, (x, y) in enumerate(uv.tolist()):
            at, _, face, _ = tree.find_nearest((x, y, 0.0))
            corner = tri[face]
            a, b, c = flat[corner]
            e, f, g = b - a, c - a, np.array(at[:2]) - a
            whole = e[0] * f[1] - e[1] * f[0]
            s = (g[0] * f[1] - g[1] * f[0]) / whole
            t = (e[0] * g[1] - e[1] * g[0]) / whole
            out[k] = (1 - s - t) * points[corner[0]] + s * points[corner[1]] + t * points[corner[2]]
        return out, turned


class Welds:
    """Which points become one when the seams weld. A stitch between two points that are one has no length,
    and the solver stops there: a cup gathered onto a band, both welded to one strap, has one at each end."""

    def __init__(self):
        self.to, self.ends = {}, []

    def _root(self, point):
        while point in self.to:
            point = self.to[point]
        return point

    def one(self, p, q):
        return self._root(p) == self._root(q)

    def join(self, a, ra, b, rb):
        """The runs to weld, or None where that would leave a stitch sewn earlier without length. Where three
        seams meet, the third finds its ends welded already."""
        ra, rb = self._apart(a, ra, b, rb)
        kept = dict(self.to)
        for p, q in zip(ra, rb, strict=True):
            p, q = self._root((a, p)), self._root((b, q))
            if p != q:
                self.to[p] = q
        if any(self.one(p, q) for p, q in self.ends):
            self.to = kept
            return None
        return ra, rb

    def stitch(self, a, ra, b, rb):
        """The runs of a seam that stays stitched, without the ends that are already one."""
        ra, rb = self._apart(a, ra, b, rb)
        self.ends += [((a, ra[k]), (b, rb[k])) for k in (0, -1) if min(len(ra), len(rb))]
        return ra, rb

    def _apart(self, a, ra, b, rb):
        for _ in range(2):
            while min(len(ra), len(rb)) > 0 and self.one((a, ra[0]), (b, rb[0])):
                ra, rb = ra[1:], rb[1:]
            ra, rb = ra[::-1], rb[::-1]
        return ra, rb


class Dressing:
    def __init__(self, pattern, figure, axes, solver, detail=1.0, drape=None):
        self.detail, self.trees, self.drape, self.rooms = detail, {}, drape, {}
        self.pattern, self.figure, self.axes, self.api = pattern, figure, axes, solver
        self.pieces, self.sewn, self.table, self.notes, self.joined = {}, set(), 0.0, [], []
        self.welds, self.places = Welds(), pattern.places(detail)
        self.materials, self.groups, self.made = {}, {}, []

    def _group(self, name, kind):
        self.made.append(self.api.create_group(name, kind))
        return self.made[-1]

    def _cloth(self, name, c):
        group = self._group(name, "SHELL")
        p = group.param
        p.use_group_bounding_box_diagonal, p.contact_gap = False, GAP
        p.shell_density, p.shell_young_modulus, p.shell_poisson_ratio = c["density"], c["young"], 0.35
        p.bend, p.friction = c["bend"], c["friction"]
        p.enable_strain_limit, p.strain_limit_percent, p.ease_in = True, c["strain"], True
        material = bpy.data.materials.new(name)  # never the user's own of that name
        self.materials[name] = material
        material.diffuse_color = (*c["color"], 1)
        material.use_nodes = True
        shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = (*c["color"], 1)
        shader.inputs["Roughness"].default_value = 0.85
        return group

    def run(self, piece, edge, a=0.0, b=1.0):
        cut = self.pieces[piece]
        return share(cut.runs[edge], a, b, piece in self.pattern.flipped, cut.at.get(edge))

    def _path(self, refs):
        """The laid edges end to end, and at each point the way out of the cloth there."""
        paths = []
        for text in refs:
            piece, *rest = self.pattern.ref(text)
            if piece not in self.pieces:
                raise ValueError(f"{text} 还没摆好，要放在更前面的 stage 或前面的位置")
            cut = self.pieces[piece]
            p, run = world(cut.obj), self.run(piece, *rest)
            third = {frozenset((int(f[i]), int(f[i - 1]))): int(f[i - 2]) for f in cut.tri for i in range(3)}
            away = np.zeros((len(run), 3))
            right = np.array([cut.obj.data.vertices[k].normal for k in run])
            for i, (a, b) in enumerate(pairwise(run)):
                c = third.get(frozenset((a, b)))
                if c is None:
                    continue
                e = (p[b] - p[a]) / np.linalg.norm(p[b] - p[a])
                w = p[a] - p[c]
                w -= (w @ e) * e
                away[i : i + 2] += w / np.linalg.norm(w)
            paths.append((p[run], away, right))
        line, away, right = paths[0]
        for q, w, n in paths[1:]:
            gap = {(i, j): np.linalg.norm(line[i] - q[j]) for i in (0, -1) for j in (0, -1)}
            i, j = min(gap, key=gap.get)
            if i == 0:
                line, away, right = line[::-1], away[::-1], right[::-1]
            if j == -1:
                q, w, n = q[::-1], w[::-1], n[::-1]
            line, away, right = (np.vstack([a, b[1:]]) for a, b in ((line, q), (away, w), (right, n)))
        return {"path": line, "away": away, "right": right}

    def _clear(self, name, points, faces, out):
        """The smallest move at which the piece touches neither the figure nor what already hangs there."""
        for o in (self.figure, *(c.obj for c in self.pieces.values())):
            if o.name not in self.trees:
                self.trees[o.name] = _tree(world(o), [f.vertices for f in o.data.polygons])
        trees = list(self.trees.values())
        off = out.mean(0)
        # a piece that goes all round has no side to move to: it opens wider instead
        off = off / np.linalg.norm(off) if np.linalg.norm(off[:2]) > 0.2 else out
        best = None
        for away, up in LIFTS:
            moved = points + away * off + (0, 0, up)
            tree = _tree(moved, faces)
            hits = sum(len(tree.overlap(t)) for t in trees)
            if best is None or hits < best[0]:
                best = (hits, moved, away, up)
            if not hits:
                break
        if best[0]:
            self.notes.append(f"{name} 起始摆位还碰着 {best[0]} 处，要改 place")
        return best[1]

    def _turned(self, name, piece, place, ring):
        """A sleeve drawn onto the arm turns and slides there; what is sewn to it later has to follow."""
        joins = []
        for a, b in self.pattern.seams:
            for mine, other in ((a, b), (b, a)):
                if mine[0] == name and other[0] in self.pieces:
                    line = _along(world(self.pieces[other[0]].obj)[self.run(*other)])
                    run = share(
                        piece.runs[mine[1]], *mine[2:], name in self.pattern.flipped, piece.at.get(mine[1])
                    )
                    joins.append((run, line))
        if not joins:
            return place
        best = None
        for turned in (0,) if place.get("cap") else range(0, 360, 20):
            for slid in (0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06):
                tried = {**place, "turned": turned, "at": place.get("at", 1.0) + slid}
                points = lay.lay(tried, piece.uv, ring, self.axes)[0]
                far = 0.0
                for run, line in joins:
                    mine = _along(points[run])
                    far += min(np.linalg.norm(mine - q, axis=1).sum() for q in (line, line[::-1]))
                if best is None or far < best[0] - 1e-6:
                    best = (far, tried)
        return best[1]

    def cut(self, name, loose):
        p, info = self.pattern, self.pattern.info[name]
        h = float(info.get("mesh", p.mesh)) * self.detail
        edges = p.outline[name]
        try:
            piece = Piece(name, edges, p.lines[name], h, self.places.get(name))
        except ValueError as error:
            raise ValueError(f"{name}：{error}") from None
        worn = self.drape is not None and name in self.drape.hung
        if worn:
            # beside a stitch the solver lets two sheets stand in each other; on finer cells that is a real
            # crossing, so every seam starts a little open and is sewn shut again
            sewn = {r[1] for seam in p.seams for r in seam if r[0] == name}
            open_ = cutting.drawn_in(
                piece.uv,
                piece.tri,
                [c for e, c in edges if e in sewn],
                self.drape.open * self.drape.cell[name],
            )
            points, flip = self.drape.lay(name, open_)
            if self.drape.open >= 1:  # finer cells reach into hollows; a layer more leaves this one alone
                points = _stretched_back(points, piece.uv, piece.tri)  # slivers across an old fold
                points = outside(points, piece.tri, self.figure, off=0.0015)
        else:
            points, flip = self._place(name, piece, edges, loose)
        ends = np.vstack([piece.tri[:, [0, 1]], piece.tri[:, [1, 2]], piece.tri[:, [2, 0]]])
        ratio, cut = (np.linalg.norm(q[ends[:, 0]] - q[ends[:, 1]], axis=1) for q in (points, piece.uv))
        ratio = ratio / cut
        if not worn and (ratio.min() < SHRUNK or ratio.max() > STRETCHED):
            self.notes.append(
                f"{name} 摆好后边长是板片的 {ratio.min():.2f} 到 {ratio.max():.2f} 倍，解算会拒绝"
            )
        wide = np.ptp(piece.uv[:, 0])
        piece.make(bpy.context, points, self.table + wide / 2, bool(flip))
        self.table += wide + 0.05
        piece.obj.data.materials.clear()
        piece.obj.data.materials.append(self.materials[info["cloth"]])
        piece.obj["mrelay_mirrored"] = name in p.flipped
        piece.obj["mrelay_folded"] = info.get("place", {}).get("kind") in ("bow", "band")
        self.pieces[name] = piece
        group = self.groups[info["cloth"]]
        group.add(piece.obj.name)
        self.api.set_rest_shape_source(
            group_uuid=group.uuid, object_name=piece.obj.name, source="UV_PATTERN",
            pattern_uv_map="Pattern", pattern_scale=1.0,
        )  # fmt: skip

    def _room(self, axis):
        """How thick the limb is along its axis, with a little air: [[distance, radius], ...]."""
        if axis not in self.rooms:
            tree = _tree(world(self.figure), [f.vertices for f in self.figure.data.polygons])
            levels = np.arange(-0.02, 0.62, 0.01)
            thick = []
            for middle, ways in zip(*lay.rings(self.axes, axis, levels), strict=True):
                hits = [tree.ray_cast(tuple(middle), tuple(w), 0.085)[3] for w in ways]
                thick.append(max((h for h in hits if h), default=0.0) + 0.006)
            wide = np.pad(thick, 4, mode="edge")
            most = np.max([wide[k : k + len(thick)] for k in range(9)], axis=0)
            wide = np.pad(most, 4, mode="edge")  # it widens slowly, or the cloth would shear
            self.rooms[axis] = np.c_[levels, np.mean([wide[k : k + len(thick)] for k in range(9)], axis=0)]
        return self.rooms[axis]

    def _place(self, name, piece, edges, loose):
        """Where a piece hangs before anything is solved."""
        p, place = self.pattern, self.pattern.info[name].get("place", {})
        ring = np.vstack([e[:-1] for _, e in edges])
        more = self._path(place["edges"]) if place.get("kind") == "follow" else {}
        if place.get("kind") == "pleats":
            half = {n for n in self.pieces if p.info[n].get("place", {}).get("kind") == "pleats"}
            worn = [self.figure, *(c.obj for n, c in self.pieces.items() if n not in half)]
            worn = [world(o) for o in worn]
            worn = np.vstack(worn)
            more = {"body": worn[np.abs(worn[:, 0]) < 0.23 * worn[:, 2].max() / MANNEQUIN]}  # not the hands
        line = None
        if "above" in place:  # a collar is hung so much above the neckline, wherever that lies
            ends = [end for ref in place["above"] for end in p.ends(ref, "")]
            line = np.vstack([world(self.pieces[e[0]].obj)[self.run(*e)] for e in ends])
            high = float(line[:, 2].mean()) + place.get("by", 0.0)
            place = {k: v for k, v in place.items() if k not in ("above", "by", "over")} | {"at": high}
        if name in p.flipped:  # its outline runs the other way along the same edge
            more = {k: v[::-1] for k, v in more.items()}
        if loose and place.get("kind") == "tube" and place.get("wrap", 350) > 300:
            if str(place.get("axis"))[:3] == "arm":
                place = {**place, "room": self._room(place["axis"])}
            place = self._turned(name, piece, place, ring)
        points, out = lay.lay(place, piece.uv, ring, self.axes, **more)
        if line is not None:
            points, out = lay.leaned(points, out, line)
        if loose and place.get("kind") != "pleats":  # those lie clear, and to push one layer creases the next
            points = self._clear(name, points, piece.tri, out)
            points = _stretched_back(points, piece.uv, piece.tri, low=0.58)  # it refuses 0.5 and 1.5
            points = outside(points, piece.tri, self.figure)
        elif loose:
            points = _stretched_back(points, piece.uv, piece.tri, low=0.58, high=1.4)
        t = points[piece.tri]
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        return points, (normal * out[piece.tri].mean(1)).sum() < 0

    def sew(self):
        due = []
        for k, (a, b) in enumerate(self.pattern.seams):
            if k in self.sewn or a[0] not in self.pieces or b[0] not in self.pieces:
                continue
            one, two = self.pieces[a[0]], self.pieces[b[0]]
            ra, rb = self.run(*a), self.run(*b)
            back = self.pattern.against.get(k)
            if back is None:
                # which way round: measured all along, since the ends of a closed ring lie together
                line, other = _along(world(one.obj)[ra]), _along(world(two.obj)[rb])
                off = [np.linalg.norm(line - o, axis=1).sum() for o in (other, other[::-1])]
                back = off[0] > off[1]
            rb = rb[::-1] if back else rb
            # a leaf turned over its stand faces the other way, and the solver joins only what faces alike
            loose = k in self.pattern.folds or not alike(one.uv[ra], two.uv[rb])
            due.append((loose, k, a, b, ra, rb))
        layered = self.drape is not None and self.drape.open < 1
        closed = set(self.drape.hung) if layered else set()
        # a stitch alone gives way under a heavy skirt; edges that are not gathered become one cloth. The
        # shortest come last: round a corner the longer ones have closed them already
        for gathered, k, a, b, ra, rb in sorted(due, key=lambda d: (d[0], len(d[4]) < 4, d[1])):
            runs = None if gathered else self.welds.join(a[0], ra, b[0], rb)
            joined = runs is not None
            ra, rb = runs or self.welds.stitch(a[0], ra, b[0], rb)
            one, two = self.pieces[a[0]].obj.name, self.pieces[b[0]].obj.name
            if min(len(ra), len(rb)) < 2:
                self.sewn.add(k)
                continue
            called = f"{k} {a[0]}.{a[1]} - {b[0]}.{b[1]}"[:60]
            pull = HELD if {a[0], b[0]} <= closed else PULL
            how = {"weld_when_closed": joined, "weld": True, "stitch_stiffness": pull}
            if k in self.pattern.folds:
                how |= {"fold_angle": self.pattern.folds[k], "fold_side": two}
            elif joined:  # pressed open: the strip along a seam is stiffer than the cloth, and lies flat
                how |= {"allowance": "open", "allowance_width": 0.01}
            self.api.sew_seam(one, ra, two, rb, name=called, **how)
            self.sewn.add(k)
            self.joined.append([one, ra, two, rb, f"{_said(a)} - {_said(b)}"])

    def arrange(self, objects):
        """The first layer round the body. Sometimes a piece comes out crumpled, one sleeve of two: a little
        more or less off the skin and it lies well, so try, and keep the best."""
        start = [np.array([v.co for v in o.data.vertices]) for o in objects]
        best, failed = None, None

        def put(places):
            for obj, co in zip(objects, places, strict=True):
                obj.data.vertices.foreach_set("co", np.asarray(co, "f4").ravel())
                obj.data.update()

        for clearance in (0.004, 0.005, 0.0035, 0.006):
            put(start)
            try:
                got = self.api.arrange_on([o.name for o in objects], clearance=clearance)
            except ValueError as error:
                failed = error
                continue
            bad = sum((got.get("crumpled") or {}).values())
            if best is None or bad < best[0]:
                best = bad, got, [np.array([v.co for v in o.data.vertices]) for o in objects]
            if not bad:
                break
        if best is None:
            raise failed
        put(best[2])
        return best[1]

    def press(self, name):
        """Lines of a piece the iron has folded: "press": {"crease": 170}."""
        info = self.pattern.info[name]
        for line, angle in info.get("press", {}).items():
            if line not in {n for n, _ in self.pattern.lines[name]}:
                raise ValueError(f"{name}：press 里的 {line} 不是它 lines 里的线")
            group = self.groups[info["cloth"]]
            self.api.set_fold_lines(
                group.uuid, self.pieces[name].obj.name, [self.run(name, line)], angle=angle
            )

    def hold(self, names):
        """Pins, as long as they are needed: once a later layer is sewn to the edge, that one holds it. A pin
        does not give way, and a skirt pulled onto a pinned waist can bring the solve to a stop."""
        on = self.pattern.layer
        free = {
            a[:2] for s in self.pattern.seams for a, b in (s, s[::-1]) if on.get(b[0], 0) > on.get(a[0], 0)
        }
        for name in names:
            for edge in self.pattern.info[name].get("hold", []):
                if (name, edge) in free:
                    continue
                self.api.hold_edge(self.pieces[name].obj.name, self.run(name, edge), self.figure.name)

    def dress(self):
        self._group("Body", "STATIC").add(self.figure.name)
        for name, c in self.pattern.cloths.items():
            self.groups[name] = self._cloth(name, c)
        for number, stage in enumerate(self.pattern.stages):
            for name in stage:
                self.cut(name, loose=number > 0 or self.drape is not None)
                self.press(name)
            self.sew()
            if number == 0 and self.drape:
                self.hold(stage)
            elif number == 0:
                got = self.arrange([self.pieces[n].obj for n in stage])
                self.notes.append(str(got["message"])[:300])
                self.trees.clear()  # everything has moved
                self.hold(stage)
                if got["stretched"]:
                    self.notes.append(f"第一层有 {got['stretched']} 个三角绷得太紧，板片要放宽")
        for k, (upper, (x, y), under) in enumerate(self.pattern.tacks):
            table = self.pieces[upper].obj["mrelay_table"]
            self.api.tack(upper, (x + table, y), under, name=f"Tack {k}", radius=0.012)


def _said(ref):
    piece, edge, a, b = ref
    return f"{piece}.{edge}" + ("" if (a, b) == (0, 1) else f"[{a:.3g}:{b:.3g}]")


def start(solver):
    found = solver.check_start_pose()
    return {
        "crossing": found.get("crossing_pairs_total", 0),
        "too_close": found.get("too_close_pairs_total", 0),
        "over_strain": len(found.get("over_strain") or []),
        "strained": sorted({str(o.get("object") or o.get("a")) for o in found.get("over_strain") or []}),
        "off_pattern": {o["object"]: o["worst_ratio"] for o in found.get("off_pattern") or []},
        "crossing_between": [(c.get("a"), c.get("b"), c.get("count")) for c in (found.get("crossing") or [])][
            :10
        ],
    }


def swapped(joined, least=0.03):
    """Seams that tie the left of the body to the right: a slip in the pattern no solve can close."""
    found = []
    for a, ra, b, rb, name in joined:
        x, y = (np.mean([points[k, 0] for k in run]) for points, run in ((_at(a), ra), (_at(b), rb)))
        if x * y < 0 and min(abs(x), abs(y)) > least:
            found.append(name)
    return found


def _at(name):
    return world(bpy.data.objects[name])


def damping(work):
    """Braking under which a hem swings out once and stops. The drape at rest is the same without it."""
    weight = points = 0.0
    for name, piece in work.pieces.items():
        a, b, c = (piece.uv[piece.tri[:, k]] for k in range(3))
        e, f = b - a, c - a
        area = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2
        weight += area * work.pattern.cloths[work.pattern.info[name]["cloth"]]["density"]
        points += len(piece.uv)
    return BRAKE * weight / points / 100  # the solver brakes a point with 100 x this x its speed, in newtons


def dress(ctx, pattern, store, body=None, axes=None, lift=40.0, detail=1.0, drape=None):
    solver = api()
    before, work = set(bpy.data.objects), None
    try:
        figure = body or mannequin(ctx, store, lift)
        points = world(figure)
        known = tape.bends(points, triangles(figure.data), guides(points))
        work = Dressing(pattern, figure, {**known, **(axes or {})}, solver, detail, drape)
        work.dress()
        if drape:
            _uncrease(work)
    except Exception:  # half a garment would only be in the way of the next try
        for group in work.made if work else []:
            group.delete()
        for obj in set(bpy.data.objects) - before:
            bpy.data.objects.remove(obj)
        for material in work.materials.values() if work else []:
            bpy.data.materials.remove(material)
        raise
    ctx.scene[SEAMS] = json.dumps(work.joined)
    ctx.scene[BODY] = figure
    solver.param.frame_rate, solver.param.use_scene_fps = FPS, False
    solver.param.frame_count = round(pattern.seconds * FPS)
    solver.param.sew_first_frames = 2 * FPS  # two seconds for the seams, then the cloth falls
    solver.param.vertex_air_damp = damping(work)
    ctx.scene.render.fps = FPS
    return work, {**start(solver), "swapped": swapped(work.joined)}


def refine(ctx, pattern, detail, path, new=()):
    """The garment on screen cut again with a finer mesh and hung where it hangs now, to be solved on from
    there: the large folds stay and the finer mesh adds the small ones."""
    solver = api()
    worn = {o.name: o for o in ctx.scene.objects if o.type == "MESH" and "mrelay_table" in o}
    if set(worn) | set(new) != set(pattern.outline):
        odd = sorted(set(worn) ^ set(pattern.outline) - set(new))
        raise ValueError(f"场景里的板片和版图对不上：{', '.join(odd[:8])}；先打开上一级的 solved.blend")
    body = ctx.scene.get(BODY)
    if body is None:
        raise ValueError("场景没记下穿衣的身体，先用 tailor.dress 穿")
    drape = Drape(worn.values())
    drape.open = 0.4 if new else 3.0  # the cells stay as they are when a layer is added
    # clearing the solver also deletes the motion of the file that is open, and that one is to be kept
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    solver.clear()
    for obj in worn.values():
        bpy.data.objects.remove(obj)
    ctx.scene.frame_start = 1
    ctx.scene.frame_set(1)
    return dress(ctx, pattern, None, body, detail=detail, drape=drape)


def layer(ctx, pattern, detail, path):
    """The next layer over what hangs there and lies still: what is on starts where it is,
    the new pieces are laid on top, and all of it is solved on. Nothing is pulled together from far away."""
    worn = {o.name for o in ctx.scene.objects if o.type == "MESH" and "mrelay_table" in o}
    if not worn:
        raise ValueError("场景里没有穿好的衣服，先打开上一层的 solved.blend")
    on = max(pattern.layer.get(n, 0) for n in worn)
    left = sorted(k for k in set(pattern.layer.values()) if k > on)
    if not left:
        raise ValueError("所有层都穿上了")
    part = pattern.upto(left[0])
    if worn != {n for n, k in pattern.layer.items() if k <= on}:
        raise ValueError(f"场景里的板片和版图前 {on + 1} 层对不上，先打开上一层的 solved.blend")
    return left[0], *refine(ctx, part, detail, path, new=set(part.outline) - worn)


def alike(a, b):
    """Whether two edges are cut into the same cells, so that the solver can join them; it allows a tenth."""
    if len(a) != len(b):
        return False
    x, y = (np.linalg.norm(np.diff(c, axis=0), axis=1) for c in (a, b))
    return bool((np.abs(x - y) <= 0.09 * np.maximum(x, y)).all())


def outside(points, faces, body, off=0.002, rounds=12):
    """Large faces cut the corner of a round body: push them out until the middle of every face and edge is
    `off` from the skin. The fine cloth is outside already, so only this difference is moved."""
    shown = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    skin = shown.to_mesh()
    tree = _tree(points_of(skin, body.matrix_world), [tuple(p.vertices) for p in skin.polygons])
    shown.to_mesh_clear()
    edges = np.unique(
        np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0
    )
    points = points.copy()
    close = np.array([tree.find_nearest(p, 0.03)[0] is not None for p in points])  # the rest need no look
    groups = [g[close[g].any(1)] for g in (faces, edges, np.arange(len(points))[:, None])]
    for _ in range(rounds):
        push, times = np.zeros_like(points), np.zeros(len(points))
        for group in groups:
            for on, at in zip(group, points[group].mean(1), strict=True):
                near, normal, _, far = tree.find_nearest(at, 0.03)
                if near is None:
                    continue
                deep = off - (far if (at - np.array(near)) @ np.array(normal) > 0 else -far)
                if deep > 1e-5:
                    push[on] += deep * np.array(normal)
                    times[on] += 1
        if not times.any():
            break
        points += push / np.maximum(times, 1)[:, None]
    return points


def _along(points, n=33):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.c_[[np.interp(np.linspace(0, d[-1], n), d, points[:, i]) for i in range(3)]].T


def open_seams(scene, points, wide=0.004):
    """Seams the solve did not pull shut, widest first, in millimetres."""
    found = {}
    for a, ra, b, rb, name in json.loads(scene.get(SEAMS, "[]")):
        if a in points and b in points:
            one, two = _along(points[a][ra]), _along(points[b][rb])  # paired either way round
            gap = min(np.linalg.norm(one - o, axis=1).max() for o in (two, two[::-1]))
            if gap > wide:
                found[name] = max(round(gap * 1000), found.get(name, 0))
    return dict(sorted(found.items(), key=lambda kv: -kv[1]))


def check(objects, near=0.013):
    """Crossing faces of what is on screen now, how many are not at a seam, the seams left open, and how fast
    the cloth still moves: a frame of cloth that is on its way says nothing about how the garment hangs."""
    graph = bpy.context.evaluated_depsgraph_get()
    seen = {}
    for obj in objects:
        shown = obj.evaluated_get(graph)
        mesh = shown.to_mesh()
        points = points_of(mesh, obj.matrix_world)
        faces = [tuple(p.vertices) for p in mesh.polygons]
        seen[obj.name] = (_tree(points, faces), faces, points)
        shown.to_mesh_clear()
    sewn = {}
    for a, ra, b, rb, _ in json.loads(bpy.context.scene.get(SEAMS, "[]")):
        for name, run in ((a, ra), (b, rb)):
            sewn.setdefault(name, set()).update(run)
    sewn = {n: seen[n][2][sorted(run)] for n, run in sewn.items() if n in seen}
    names, pairs, away = list(seen), {}, 0
    gaps = open_seams(bpy.context.scene, {n: s[2] for n, s in seen.items()})
    for i, a in enumerate(names):
        tree, faces, points = seen[a]
        for b in names[i:]:
            if a == b and "Pattern" not in bpy.data.objects[a].data.uv_layers and SEAMS in bpy.context.scene:
                continue  # her toes are not the garment's business
            found = crossings(tree, faces) if a == b else crossings(tree, faces, seen[b][0])
            if found:
                pairs[f"{a} / {b}"] = len(found)
            skin = [n for n in (a, b) if "Pattern" not in bpy.data.objects[n].data.uv_layers]
            for f, g in found:
                if a != b and len(skin) == 1:
                    # a flat face over a round body cuts its corner; it is through where a point is in
                    cloth, face = (b, seen[b][1][g]) if skin[0] == a else (a, faces[f])
                    if not any(sunk(seen[skin[0]][0], p) for p in seen[cloth][2][list(face)]):
                        continue
                # where they cross, from both faces alike; only cloth sewn there, on both sides, may touch
                at = (points[list(faces[f])].mean(0) + seen[b][2][list(seen[b][1][g])].mean(0)) / 2
                away += not all(
                    n in sewn and np.linalg.norm(sewn[n] - at, axis=1).min() <= near for n in {a, b}
                )
    return {"pairs": pairs, "total": sum(pairs.values()), "away_from_seams": int(away), "open_seams_mm": gaps,
            "speed_mm_s": speed(objects), "rough": rough(objects, {n: v[2] for n, v in seen.items()}),
            }  # fmt: skip


def sunk(tree, point, by=0.001):
    """Whether a point lies under the skin."""
    near, normal, _, _ = tree.find_nearest(point)
    return near is not None and float(np.dot(np.subtract(point, near), normal)) < -by


def rough(objects, points):
    """Pieces that do not lie as a pressed garment does, with the reason. See smooth.py."""
    flat, gathered = {}, set()
    for obj in objects:
        if "mrelay_runs" in obj and len(points[obj.name]) == len(obj.data.vertices):
            layer, uv = obj.data.uv_layers["Pattern"].data, np.zeros((len(obj.data.vertices), 2))
            for loop in obj.data.loops:
                uv[loop.vertex_index] = layer[loop.index].uv
            flat[obj.name] = uv
    for a, ra, b, rb, _ in json.loads(bpy.context.scene.get(SEAMS, "[]")):
        if a in flat and b in flat:
            x, y = (
                float(np.linalg.norm(np.diff(flat[n][r], axis=0), axis=1).sum())
                for n, r in ((a, ra), (b, rb))
            )
            gathered |= {a} if x > 1.12 * y else {b} if y > 1.12 * x else set()
    found = {}
    for name, uv in flat.items():
        got = smooth.measure(points[name], uv, triangles(bpy.data.objects[name].data))
        if bpy.data.objects[name].get("mrelay_folded"):
            continue  # the folds of a bow are the bow
        why = smooth.verdict(got, name in gathered, float(np.ptp(uv, axis=0).min()))
        if why:
            found[name] = {**got, "why": why}
    return dict(sorted(found.items(), key=lambda kv: -kv[1]["creased"]))


def speed(objects):
    """What 99 of 100 points of the cloth stay under since the frame before; None on the first frame."""
    scene = bpy.context.scene
    now = scene.frame_current
    cloth = [o for o in objects if "Pattern" in o.data.uv_layers]
    if not cloth or now <= scene.frame_start:
        return None
    seen = []
    for frame in (now - 1, now):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        points = []
        for obj in cloth:
            mesh = obj.evaluated_get(graph).data
            points.append(points_of(mesh, obj.matrix_world))
        seen.append(np.vstack(points))
    return round(rest.steps(seen)[0] * scene.render.fps, 1)
