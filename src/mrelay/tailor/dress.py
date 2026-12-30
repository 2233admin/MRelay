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
from . import lay

FIGURE = "Figure"
EXAMPLE = "tailor-pencil-skirt"
SHOULDER = (0.165, 1.37)
SEAMS = "mrelay_tailor_seams"
GAP = 0.0012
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
    return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def guides(points):
    """The axes of a standing figure in metres, arms out: body, neck, both arms from the shoulder on."""
    out = {"body": [[0, 0, 0], [0, 0, 1]], "neck": [[0, 0.014, 0], [0, 0, 1]]}
    for side, s in (("L", 1), ("R", -1)):
        reach = points[points[:, 0] * s > 0.25]
        if not len(reach):
            continue
        tip = reach[np.argmax(reach[:, 0] * s)]
        start = np.array((s * 0.178, 0, 1.369))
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
    def __init__(self, name, edges, lines, h):
        self.name, self.obj = name, None
        self.uv, self.tri, self.runs = cutting.mesh(edges, lines, h)

    def make(self, ctx, points, table, flip):
        """The object where it starts; its UV map "Pattern" is the flat piece in metres, moved by `table`."""
        mesh = bpy.data.meshes.new(self.name)
        tri = self.tri[:, ::-1] if flip else self.tri
        mesh.from_pydata(points.tolist(), [], tri.tolist())
        mesh.shade_smooth()
        self.obj = bpy.data.objects.new(self.name, mesh)
        ctx.scene.collection.objects.link(self.obj)
        layer = mesh.uv_layers.new(name="Pattern")
        layer.uv.foreach_set("vector", np.add(self.uv, (table, 0))[tri.ravel()].astype("f4").ravel())


class Dressing:
    def __init__(self, pattern, figure, axes, solver):
        self.pattern, self.figure, self.axes, self.api = pattern, figure, axes, solver
        self.pieces, self.sewn, self.table, self.notes, self.joined = {}, set(), 0.0, [], []
        body = solver.create_group("Body", "STATIC")
        body.add(figure.name)
        self.groups = {name: self._cloth(name, c) for name, c in pattern.cloths.items()}

    def _cloth(self, name, c):
        group = self.api.create_group(name, "SHELL")
        p = group.param
        p.use_group_bounding_box_diagonal, p.contact_gap = False, GAP
        p.shell_density, p.shell_young_modulus, p.shell_poisson_ratio = c["density"], c["young"], 0.35
        p.bend, p.friction = c["bend"], c["friction"]
        p.enable_strain_limit, p.strain_limit_percent, p.ease_in = True, c["strain"], True
        material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        material.diffuse_color = (*c["color"], 1)
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*c["color"], 1)
        shader.inputs["Roughness"].default_value = 0.85
        return group

    def run(self, piece, edge, a=0.0, b=1.0):
        return self._share(self.pieces[piece].runs[edge], a, b)

    @staticmethod
    def _share(run, a, b):
        r = [int(k) for k in run]
        n = len(r) - 1
        first = min(round(a * n), n - 1)
        return r[first : max(round(b * n), first + 1) + 1]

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
        shown = [self.figure, *(c.obj for c in self.pieces.values())]
        trees = [_tree(world(o), [f.vertices for f in o.data.polygons]) for o in shown]
        off = out.mean(0)
        off = off / np.linalg.norm(off) if np.linalg.norm(off) > 0.2 else np.zeros(3)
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
                    joins.append((self._share(piece.runs[mine[1]], *mine[2:]), line))
        if not joins:
            return place
        best = None
        for turned in range(0, 360, 20):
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
        h = float(info.get("mesh", p.mesh))
        edges = p.outline[name]
        piece = Piece(name, edges, p.lines[name], h)
        place = info.get("place", {})
        ring = np.vstack([e[:-1] for _, e in edges])
        more = self._path(place["edges"]) if place.get("kind") == "follow" else {}
        if name in p.flipped:  # its outline runs the other way along the same edge
            more = {k: v[::-1] for k, v in more.items()}
        if loose and place.get("kind") == "tube" and place.get("wrap", 350) > 300:
            place = self._turned(name, piece, place, ring)
        points, out = lay.lay(place, piece.uv, ring, self.axes, **more)
        if loose:
            points = self._clear(name, points, piece.tri, out)
        ends = np.vstack([piece.tri[:, [0, 1]], piece.tri[:, [1, 2]], piece.tri[:, [2, 0]]])
        ratio, cut = (np.linalg.norm(q[ends[:, 0]] - q[ends[:, 1]], axis=1) for q in (points, piece.uv))
        ratio = ratio / cut
        if ratio.min() < SHRUNK or ratio.max() > STRETCHED:
            self.notes.append(
                f"{name} 摆好后边长是板片的 {ratio.min():.2f} 到 {ratio.max():.2f} 倍，解算会拒绝"
            )
        t = points[piece.tri]
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        flip = (normal * out[piece.tri].mean(1)).sum() < 0
        wide = np.ptp(piece.uv[:, 0])
        piece.make(bpy.context, points, self.table + wide / 2, bool(flip))
        self.table += wide + 0.05
        piece.obj.data.materials.clear()
        piece.obj.data.materials.append(bpy.data.materials[info["cloth"]])
        self.pieces[name] = piece
        group = self.groups[info["cloth"]]
        group.add(piece.obj.name)
        self.api.set_rest_shape_source(
            group_uuid=group.uuid, object_name=piece.obj.name, source="UV_PATTERN",
            pattern_uv_map="Pattern", pattern_scale=1.0,
        )  # fmt: skip

    def sew(self):
        for k, (a, b) in enumerate(self.pattern.seams):
            if k in self.sewn or a[0] not in self.pieces or b[0] not in self.pieces:
                continue
            one, two = self.pieces[a[0]], self.pieces[b[0]]
            ra, rb = self.run(*a), self.run(*b)
            p, q = world(one.obj), world(two.obj)

            # two runs that go the same way: measured all along, since the ends of a closed ring lie together
            line, other = _along(p[ra]), _along(q[rb])
            if np.linalg.norm(line - other, axis=1).sum() > np.linalg.norm(line - other[::-1], axis=1).sum():
                rb = rb[::-1]
            self.api.sew_seam(
                one.obj.name, ra, two.obj.name, rb, name=f"{k} {a[0]}.{a[1]} - {b[0]}.{b[1]}"[:60]
            )
            self.sewn.add(k)
            self.joined.append([one.obj.name, ra, two.obj.name, rb])

    def dress(self):
        for number, stage in enumerate(self.pattern.stages):
            for name in stage:
                self.cut(name, loose=number > 0)
            self.sew()
            if number == 0:
                got = self.api.arrange_on([self.pieces[n].obj.name for n in stage], clearance=0.004)
                self.notes.append(str(got["message"])[:300])
                if got["stretched"]:
                    self.notes.append(f"第一层有 {got['stretched']} 个三角绷得太紧，板片要放宽")


def start(solver):
    found = solver.check_start_pose()
    return {
        "crossing": found.get("crossing_pairs_total", 0),
        "too_close": found.get("too_close_pairs_total", 0),
        "over_strain": len(found.get("over_strain") or []),
        "crossing_between": [(c.get("a"), c.get("b"), c.get("count")) for c in (found.get("crossing") or [])][
            :10
        ],
    }


def dress(ctx, pattern, store, body=None, axes=None, lift=40.0):
    solver = api()
    figure = body or mannequin(ctx, store, lift)
    work = Dressing(pattern, figure, {**guides(world(figure)), **(axes or {})}, solver)
    work.dress()
    ctx.scene[SEAMS] = json.dumps(work.joined)
    settle = max(10, round(pattern.frames * 0.3))
    solver.param.frame_count = pattern.frames
    solver.param.gravity = (0, 0, -0.5)  # first the seams close, then the cloth falls
    solver.param.dyn("gravity").time(settle).hold().time(round(settle * 1.7)).change((0, 0, -9.8))
    return work, start(solver)


def _along(points, n=33):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.c_[[np.interp(np.linspace(0, d[-1], n), d, points[:, i]) for i in range(3)]].T


def open_seams(scene, points, wide=0.01):
    """Seams the solve did not pull shut, widest first, in millimetres."""
    found = {}
    for a, ra, b, rb in json.loads(scene.get(SEAMS, "[]")):
        if a in points and b in points:
            gap = np.linalg.norm(_along(points[a][ra]) - _along(points[b][rb]), axis=1).max()
            if gap > wide:
                found[f"{a} - {b}"] = max(round(gap * 1000), found.get(f"{a} - {b}", 0))
    return dict(sorted(found.items(), key=lambda kv: -kv[1]))


def check(objects, near=0.013):
    """Crossing faces of what is on screen now, how many are not at a seam, and the seams left open."""
    graph = bpy.context.evaluated_depsgraph_get()
    seen = {}
    for obj in objects:
        shown = obj.evaluated_get(graph)
        mesh = shown.to_mesh()
        points = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
        faces = [tuple(p.vertices) for p in mesh.polygons]
        count = {}
        for f in faces:
            for a, b in zip(f, f[1:] + f[:1], strict=True):
                count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
        rim = points[sorted({v for e, n in count.items() if n == 1 for v in e})]
        seen[obj.name] = (_tree(points, faces), faces, points, rim)
        shown.to_mesh_clear()
    rims = np.vstack([s[3] for s in seen.values() if len(s[3])] or [np.full((1, 3), 1e9)])
    names, pairs, away = list(seen), {}, 0
    gaps = open_seams(bpy.context.scene, {n: s[2] for n, s in seen.items()})
    for i, a in enumerate(names):
        tree, faces, points, _ = seen[a]
        for b in names[i:]:
            found = crossings(tree, faces) if a == b else crossings(tree, faces, seen[b][0])
            if found:
                pairs[f"{a} / {b}"] = len(found)
            for f, _ in found:
                away += np.linalg.norm(rims - points[list(faces[f])].mean(0), axis=1).min() > near
    return {"pairs": pairs, "total": sum(pairs.values()), "away_from_seams": int(away), "open_seams_mm": gaps}
