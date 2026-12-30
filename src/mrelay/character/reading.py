# SPDX-License-Identifier: GPL-3.0-only
"""From a drawn sheet to a model without trying numbers: the head is measured and moved first, then every lock is read
off the drawing and solved once."""

from __future__ import annotations

import json

import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import drawing, landmarks, ops, solve, strokes

EYES = ("Lash", "Sclera", "Iris", "Pupil", "Amber", "Shade", "Shine", "Spark", "Accent")
EAR = "耳部取样"  # the vertex group of the doll's ear
EAR_REACH = 0.35  # how far around the ears the skin slides with them
REACH = 0.42  # how far around a landmark the head goes with it, as a share of its height
LINE = 0.007  # as thick as a drawn line, as a share of the height of the head: no edge is known better
PROFILE = 0.012  # so far, as a share of the height of the head, the edge of the face may be off the drawing
LEVEL = (
    0.1  # of the head: a chin that two views put farther apart in height than this was misread from the side
)
CLOSE = 0.03  # a face whose landmarks and edge are all this near to the drawing stays as it was made: only the ears move


def boxes(told, shape, views=("front", "right", "left")):
    """Where every view lies in a picture of that shape."""
    if not isinstance(told, dict) or "front" not in told or set(told) - set(views):
        raise ValueError(
            'views 写 {"front": [左, 上, 右, 下], "right": [...], "left": [...]}，每个头一框，front 要有'
        )
    return {n: ops._box(b, shape, f"views 的 {n}", 40) for n, b in told.items()}


class Head:
    """The head of the scene and what lies on it, measured as a picture of it."""

    def __init__(self, ctx, name):
        ctx.view_layer.update()
        self.ctx, self.name = ctx, name
        self.head = ctx.view_layer.objects.get(name)
        if self.head is None or self.head.type != "MESH":
            raise ValueError(f"没有头 {name}，先用 character.base")
        start = name.rsplit(".", 1)[0] + "."
        near = [o for o in ctx.view_layer.objects if o.type == "MESH" and o.name.startswith(start)]
        self.face = [o for o in near if o is not self.head and not o.name.endswith(".Body")]
        self.eyes = [o for o in self.face if any(f".{n}" in o.name for n in EYES)]
        self.lips = [o for o in self.face if ".Lip" in o.name]
        if not self.eyes:
            raise ValueError(f"{start} 没有眼睛的物体，量不了脸")
        self.body = ctx.view_layer.objects.get(start + "Body")

    def stands(self):
        """Raise unless the doll is as high as it comes and stands on the origin. How thick a lock is, how deep it is
        rooted, how far one lies off the other are lengths on that doll, and left and right mirror at x = 0. On another
        one all that would go wrong without a word."""
        p = ops._triangles([self.head, *([self.body] if self.body else [])]).reshape(-1, 3)
        high, aside = float(np.ptp(p[:, 2])), float(p[:, 0].max() + p[:, 0].min()) / 2
        if self.body and abs(high / ops.DOLL_HEIGHT - 1) > 0.15:
            raise ValueError(
                f"从图读头发只认 {ops.DOLL_HEIGHT} 高的人偶，现在 {high:.2f}：用 character.base height={ops.DOLL_HEIGHT} "
                "重新载入，lines 的 unit 也按这个高度算；头发做完再一起缩放"
            )
        if abs(aside) > 0.02 * ops.DOLL_HEIGHT:
            raise ValueError(f"人偶要站在原点，左右对称的中线在 x = 0，现在在 x = {aside:.2f}")

    def kept(self):
        """The head as it is now; what comes back puts everything there again."""
        points = []
        for mesh in {o.data for o in [self.head, *self.face]}:
            shapes = mesh.shape_keys.key_blocks if mesh.shape_keys else ()
            points += [(mesh, b, ops._coords(b)) for b in (mesh.vertices, *(k.data for k in shapes))]
        notes = {k: self.head.get(k) for k in ("fitted", "given")}

        def back():
            for mesh, block, at in points:
                block.foreach_set("co", at.ravel())
                mesh.update()
            for name, note in notes.items():
                if note is not None:
                    self.head[name] = note
                elif name in self.head:
                    del self.head[name]
            self.ctx.view_layer.update()

        return back

    def ear(self):
        """Which triangles of the head are ear, in the order of `_triangles`."""
        graph = self.ctx.evaluated_depsgraph_get()
        seen = self.head.evaluated_get(graph)
        mesh = seen.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            groups = [g.index for g in self.head.vertex_groups if EAR in g.name]
            if not groups:
                return None
            on = np.array(
                [any(g.group in groups and g.weight > 0.5 for g in v.groups) for v in mesh.vertices]
            )
            mesh.calc_loop_triangles()
            index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
            mesh.loop_triangles.foreach_get("vertices", index)
            return on[index.reshape(-1, 3)].any(1)
        finally:
            seen.to_mesh_clear()

    def points(self, objects):
        return np.vstack(
            [
                ops._coords(o.data.vertices) @ np.array(o.matrix_world)[:3, :3].T + o.matrix_world.translation
                for o in objects
            ]
        )

    def ear_points(self):
        groups = [g.index for g in self.head.vertex_groups if EAR in g.name]
        p = self.points([self.head])
        on = [any(g.group in groups and g.weight > 0.5 for g in v.groups) for v in self.head.data.vertices]
        return p[np.array(on, bool)]

    def look(self, view, sheet, turn=0.0, fine=2):
        """The landmarks of the model in one view, in pixels of the sheet."""
        axis, sign, _, _ = ops.SEEN[view]
        shown = [self.head, *self.eyes, *self.lips]
        corners = ops._turned(ops._triangles(shown).reshape(-1, 3), view, turn)
        unit, middle = sheet["unit"], sheet["views"][view]
        x, y = corners[:, axis] * sign / unit + middle, sheet["ground"] - corners[:, 2] / unit
        box = [int(x.min()) - 2, int(y.min()) - 2, int(x.max()) + 3, int(y.max()) + 3]
        near = {"unit": unit / fine, "ground": sheet["ground"] * fine, "views": {view: middle * fine}}
        first = []
        ids, _, _ = ops._seen(
            shown, view, near, [q * fine for q in box], ops._spin(view, {view: turn}), faces=first
        )
        rows = lambda mask: np.nonzero(mask)  # noqa: E731

        def told(mask):
            if mask.sum() < 4:
                return None
            a = np.array(landmarks.box_of(rows(mask)), float) / fine
            return {"box": (a + np.tile(box[:2], 2)).tolist()}

        out = {}
        eyes = (ids >= 1) & (ids <= len(self.eyes))
        if view == "front":
            at = (np.arange(ids.shape[1]) + 0.5) / fine + box[0]
            out["eye.R"], out["eye.L"] = told(eyes & (at < middle)), told(eyes & (at > middle))
        else:  # only the near one: the far eye may show beside the nose
            side = 1 if view == "right" else -1
            close = [o for o in self.eyes if self.points([o])[:, 0].mean() * side > 0]
            out["eye"] = told(np.isin(ids, [shown.index(o) for o in close]))
        if self.lips:  # by its points: from the side it is seen edge on
            lips = np.arange(len(corners)) >= sum(
                len(ops._triangles([o])) * 3 for o in shown[: 1 + len(self.eyes)]
            )
            out["mouth"] = {
                "box": [float(q) for q in (x[lips].min(), y[lips].min(), x[lips].max(), y[lips].max())]
            }
        ear = self.ear()
        if ear is not None:
            count = len(ear)
            on = (ids == 0) & np.where(first[0] < count, ear[np.minimum(first[0], count - 1)], False)
            if view == "front":
                out["ear.R"], out["ear.L"] = told(on & (at < middle)), told(on & (at > middle))
            else:
                out["ear"] = told(on)
        whole = ids >= 0
        if view == "front":
            column = whole[:, int((middle - box[0]) * fine) - 2 : int((middle - box[0]) * fine) + 3].any(1)
            out["chin"] = {"at": [middle, (np.flatnonzero(column).max() + 1) / fine + box[1]]}
        else:
            ahead = -1 if view == "right" else 1
            if out["eye"] is None:
                raise ValueError(f"从 {view} 看不见模型的眼睛，量不了脸：头挪偏了，或眼睛被挡住")
            eye = out["eye"]["box"]
            mouth = out.get("mouth", {"box": [0, eye[3] + 0.5 * (eye[2] - eye[0]), 0, 0]})["box"]
            tips = {}
            for y in range(int((eye[3] - box[1]) * fine), int((mouth[1] - box[1]) * fine)):
                line = np.flatnonzero(whole[y])
                if len(line):
                    tips[y] = line.min() if ahead < 0 else line.max() + 1
            if tips:
                far = max(x * ahead for x in tips.values())
                y = float(np.median([y for y, x in tips.items() if x * ahead >= far - 0.5]))
                out["nose"] = {"at": [far * ahead / fine + box[0], y / fine + box[1]]}
            out["chin"] = {"at": [eye[0], (np.flatnonzero(whole.any(1)).max() + 1) / fine + box[1]]}
        return {n: x for n, x in out.items() if x}

    def profile(self, view, sheet, turn, rows):
        """Where the head ends toward the face in these rows of a side view: (columns, points in space)."""
        axis, sign, _, _ = ops.SEEN[view]
        corners = ops._triangles([self.head]).reshape(-1, 3)
        turned = ops._turned(corners, view, turn)
        x = turned[:, axis] * sign / sheet["unit"] + sheet["views"][view]
        y = sheet["ground"] - turned[:, 2] / sheet["unit"]
        ahead = -1 if view == "right" else 1
        three = np.arange(len(x)).reshape(-1, 3)
        a, b = np.concatenate([three[:, [0, 1]], three[:, [1, 2]], three[:, [2, 0]]]).T
        found, spots = [], []
        for row in rows:
            cross = np.flatnonzero((y[a] - row) * (y[b] - row) < 0)
            if not len(cross):
                found.append(np.nan)
                spots.append([np.nan] * 3)
                continue
            i, j = a[cross], b[cross]
            share = (row - y[i]) / (y[j] - y[i])
            at = x[i] + share * (x[j] - x[i])
            k = (at * ahead).argmax()
            found.append(at[k])
            spots.append(corners[i[k]] + share[k] * (corners[j[k]] - corners[i[k]]))
        return np.array(found), np.array(spots)

    def lash(self):
        """The points of her left eye that a drawing shows as its frame."""
        p = self.points([o for o in self.eyes if ".Lash" in o.name] or self.eyes)
        return p[p[:, 0] > 0]

    def spots(self):
        """The middle of every landmark in space, on her left side."""
        half = lambda p: p[p[:, 0] > 0]  # noqa: E731
        head = self.points([self.head])
        eye = self.lash()
        out = {"eye": (eye.min(0) + eye.max(0)) / 2}
        if self.lips:
            lips = self.points(self.lips)
            out["mouth"] = np.r_[0, (lips.min(0) + lips.max(0))[1:] / 2]
        front = head[(head[:, 0] < 0.05 * np.ptp(head[:, 0]) + 1e-6) & (head[:, 2] < eye[:, 2].min())]
        out["nose"] = np.r_[0, front[front[:, 1].argmin()][1:]]
        ear = self.ear_points()
        if len(ear):
            out["ear"] = half(ear).mean(0) if len(half(ear)) else ear.mean(0)
        return out

    def anchors(self):
        """{landmark: points that go with it as one}, on her left side."""
        head = self.points([self.head])
        head = head[head[:, 0] > -1e-6]
        thin = lambda p, n: p[np.linspace(0, len(p) - 1, min(n, len(p))).astype(int)]  # noqa: E731
        eye = self.points([o for o in self.eyes if ".Lash" in o.name or ".Sclera" in o.name] or self.eyes)
        eye = eye[(eye[:, 0] > 0) & (eye[:, 1] < np.median(eye[:, 1]) + 0.1)]
        out = {"eye": thin(eye, 24)}
        if self.lips:
            lips = self.points(self.lips)
            out["mouth"] = thin(lips[lips[:, 0] > -1e-6], 9)
        spots = self.spots()
        near = lambda p, n: head[np.argsort(np.linalg.norm(head - p, axis=1))[:n]]  # noqa: E731
        out["nose"] = near(spots["nose"], 5)
        front = head[(head[:, 1] < head[:, 1].min() + 0.3 * np.ptp(head[:, 1])) & (head[:, 0] < 0.05)]
        out["chin"] = near(front[front[:, 2].argmin()], 4)
        ear = self.ear_points()
        if len(ear):
            out["ear"] = thin(ear[ear[:, 0] > 0] if (ear[:, 0] > 0).any() else ear, 60)
        return out

    def pinned(self):
        """The rim where the head meets the neck: the body stays."""
        edges = {}
        for p in self.head.data.polygons:
            for a, b in p.edge_keys:
                edges[a, b] = edges.get((a, b), 0) + 1
        p = self.points([self.head])
        rim = {i for e, n in edges.items() if n == 1 for i in e}
        rim = [i for i in rim if abs(p[i, 0]) > 1e-4 or p[i, 2] < p[:, 2].min() + 0.05]
        low = p[rim]
        low = low[low[:, 2] < p[:, 2].min() + 0.25 * np.ptp(p[:, 2])]
        return low[low[:, 0] > -1e-6]

    def warp(self, move):
        """Move all points of the head and of what lies on it, and every shape key along with them."""
        for mesh, obj in {o.data: o for o in [self.head, *self.face]}.items():
            world = np.array(obj.matrix_world)
            back = np.linalg.inv(world)
            put = lambda p, m: p @ m[:3, :3].T + m[:3, 3]  # noqa: E731
            blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else None
            rest = ops._coords(blocks[0].data if blocks else mesh.vertices)
            far = put(move(put(rest, world)), back) - rest
            for block in blocks or ():
                block.data.foreach_set("co", (ops._coords(block.data) + far).ravel())
            mesh.vertices.foreach_set("co", (rest + far).ravel())
            mesh.update()
        self.ctx.view_layer.update()


def _moved_by(told):
    """A move as it is written in the face file."""
    if "ear" in told:
        return landmarks.Slide(*(told[k] for k in ("ear", "move", "reach", "center", "table")))
    return landmarks.Warp(
        *(np.array(told[k], float).reshape(-1, 3) for k in ("at", "move", "pinned")), told["reach"]
    )


def apply_fit(ctx, name, fit):
    """Put the head where `character.face_fit` found it to belong; once, however often it is asked."""
    head = Head(ctx, name)
    told = json.dumps(fit["warps"])
    if "fitted" in head.head:
        if head.head["fitted"] == told:
            return False
        raise ValueError(f"{name} 已经按另一张图挪过了，重新载入素体再用")
    for w in fit["warps"]:
        head.warp(_moved_by(w))
    head.head["fitted"] = told
    return True


def _given(table, center, points):
    """The share by which the head gives way toward `center` at these points; `table` runs from the top down and round."""
    table = np.asarray(table, float)
    h, w = table.shape
    off = points - center
    size = np.maximum(np.linalg.norm(off, axis=1), 1e-9)
    a = np.clip(np.arccos(np.clip(off[:, 2] / size, -1, 1)) / np.pi * h - 0.5, 0, h - 1.001)
    b = np.arctan2(off[:, 1], off[:, 0]) / (2 * np.pi) * w
    i, j = np.floor(a).astype(int), np.floor(b).astype(int)
    s, t = a - i, b - j
    get = lambda di, dj: table[i + di, (j + dj) % w]  # noqa: E731
    return (1 - s) * ((1 - t) * get(0, 0) + t * get(0, 1)) + s * ((1 - t) * get(1, 0) + t * get(1, 1))


def give(ctx, name, given):
    """Take the head in under the hair: {"center", "table"} or None. What was taken in before is put back first."""
    head = Head(ctx, name)
    text = json.dumps(given)
    if head.head.get("given", "null") == text:
        return
    for told, back in ((json.loads(head.head.get("given", "null")), True), (given, False)):
        if told is None:
            continue
        center = np.array(told["center"], float)

        def move(p, told=told, back=back, center=center):
            share = 1 - _given(told["table"], center, p)[:, None]  # along the ray, so it can be undone
            return center + (p - center) * (1 / share if back else share)

        head.warp(move)
    head.head["given"] = text


def settle(ctx, name, told):
    """The head as a recipe wants it: moved to the drawing, then taken in under the hair."""
    Head(ctx, name).stands()
    apply_fit(ctx, name, told)
    give(ctx, name, told.get("given"))


def measure(head, drawn, sheet, turns):
    model = {view: head.look(view, sheet, turns.get(view, 0)) for view in drawn}
    rows = landmarks.compare(drawn, model, sheet["unit"])
    for r in rows:
        told = drawn[r["view"]][r["name"]]
        r["weight"] = {w: k for w, _, k in landmarks._numbers(r["name"], told, r["view"])}
    return rows


def _profiles(head, lines, sheet, turns):
    """{side view: (misses in pixels, more is too far back; points of the head)} along the drawn edge of the face."""
    out = {}
    for view, line in lines.items():
        found, spots = head.profile(view, sheet, turns.get(view, 0), line[:, 1])
        miss = (found - line[:, 0]) * (1 if view == "right" else -1)
        good = np.isfinite(miss)
        if good.any():
            out[view] = landmarks.smooth(miss[good]), spots[good]
    return out


def _forward(profiles, sheet, turns, size, count=10):
    """The points on the middle line of a face and how far each has to move in depth, by all side views together."""
    high = [s[:, 2] for _, s in profiles.values()]
    z = np.linspace(min(h.min() for h in high), max(h.max() for h in high), count)
    moves, depth = [], []
    for view, (miss, spots) in profiles.items():
        order = np.argsort(spots[:, 2])
        inside = (z >= spots[:, 2].min() - 1e-6) & (z <= spots[:, 2].max() + 1e-6)
        read = lambda a: np.where(inside, np.interp(z, spots[order, 2], a[order]), np.nan)  # noqa: B023, E731
        moves.append(read(-miss * sheet["unit"] / np.cos(np.radians(turns.get(view, 0)))))
        depth.append(read(spots[:, 1]))
    move = np.nanmean(moves, 0)
    even = np.polyval(
        np.polyfit(z - z.mean(), move, 2), z - z.mean()
    )  # the whole face, not a dent here and a shelf there
    even = np.sign(even) * np.maximum(np.abs(even) - LINE * size, 0)
    return np.stack([np.zeros(count), np.nanmean(depth, 0), z], 1), even


def _heights(anchors, moves):
    """(heights, moves up) of what lies on the middle line, from the bottom up."""
    told = sorted((anchors[n][:, 2].mean(), moves[n][2]) for n in ("chin", "mouth", "nose") if n in moves)
    return zip(*told, strict=True) if told else ([0], [0])


def _or_as_before(work):
    """`work` on a head, which is put back as it was when that raises or comes out wrong. A recipe moves it again."""

    def run(ctx, v):
        back = Head(ctx, v["head"]).kept()
        try:
            result = work(ctx, v)
        except Exception:
            back()
            raise
        if not result.ok:
            back()
        return result

    return run


def _face_fit(ctx, v):
    root = prefs.project_root()
    sheet = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
    sheet = {
        "unit": sheet["unit"],
        "ground": sheet["ground"],
        "views": dict(sheet["views"]) | json.loads(v["middle"]),
    }
    rgb = ops._drawing(v["sheet"])
    views, two = boxes(json.loads(v["views"]), rgb.shape), drawing.pick(rgb, json.loads(v["colours"]))
    given = json.loads(v["features"])
    drawn, lines = {}, {}
    for view, (x0, y0, x1, y1) in views.items():
        own = {n: [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] for n, b in given.get(view, {}).items()}
        found = landmarks.read(rgb[y0:y1, x0:x1], two, view, own)
        for told in found.values():
            for key in told:
                told[key] = [q + (x0 if i % 2 == 0 else y0) for i, q in enumerate(told[key])]
        need = {"front": {"eye.L", "eye.R"}}.get(view, {"eye", "nose"})
        if missing := need - set(found):
            raise ValueError(f"{view} 没认出 {sorted(missing)}：框小一点只留头，或用 features 给出它的框")
        if "profile" in found:
            lines[view] = np.array(found.pop("profile")["line"]).reshape(-1, 2)
        drawn[view] = found
    head = Head(ctx, v["head"])
    if "fitted" in head.head:
        raise ValueError(f"{v['head']} 已经挪过了，重新载入素体再量")
    head.stands()
    tall = float(np.ptp(head.points([head.head])[:, 2]))
    landmarks.agree(drawn, LEVEL * tall / sheet["unit"])
    spots, turns = head.spots(), {}
    for view in [n for n in drawn if n != "front"]:
        side = 1 if view == "right" else -1
        if view not in sheet["views"]:  # the nose tells where the middle is
            sheet["views"][view] = drawn[view]["nose"]["at"][0] - spots["nose"][1] * side / sheet["unit"]
        across = {
            n: t["at"][0] if "at" in t else (t["box"][0] + t["box"][2]) / 2 for n, t in drawn[view].items()
        }
        across = {n: x * side for n, x in across.items() if n != "chin"}
        found = landmarks.turn_of(
            across,
            spots | {"eye": head.lash()},
            sheet["unit"],
            sheet["views"][view] * side,
            size=tall / sheet["unit"],
        )
        if found:
            turns[view], sheet["views"][view] = found[0], found[1] * side
    first = rows = measure(head, drawn, sheet, turns)
    edge = edges = _profiles(head, lines, sheet, turns)
    far = max((np.abs(m).max() for m, _ in edge.values()), default=0) * sheet["unit"]
    good = bool(max([far, *(r["size"] for r in first if not r["name"].startswith("ear"))]) <= CLOSE * tall)
    warps = []
    for k in range(v["rounds"]):
        moves, anchors = landmarks.solve(rows, turns, sheet["unit"]), head.anchors()
        if good:  # moving it by a few pixels makes it no truer, but it would lose its form
            moves = {n: m for n, m in moves.items() if n == "ear"}
        if edges and not good:
            # Depth on the middle line is what the edge of the face says. A drawn mouth lies inside it: it is a line without
            # depth, and following it leaves a pit there and a cone for a nose.
            spine, deep = _forward(edges, sheet, turns, tall)
            for n in ("mouth", "nose", "chin"):
                if n in moves:
                    high = anchors[n][:, 2].mean()
                    moves[n] = np.array(
                        [0, np.interp(high, spine[:, 2], deep), moves[n][2] * (k == 0 or n != "mouth")]
                    )
            moves["profile"] = np.stack(
                [0 * deep, deep, np.interp(spine[:, 2], *_heights(anchors, moves))], 1
            )
            anchors["profile"] = spine
            anchors.pop("nose", None)
        elif "mouth" in moves:
            moves["mouth"] = moves["mouth"] * [0, 0.5, 1] * (k == 0)
        names = [n for n in anchors if n in moves]
        if not names or max(np.linalg.norm(moves[n], axis=-1).max() for n in names) < 0.004:
            break
        if "ear" in names and np.linalg.norm(moves["ear"]) >= 0.004:  # along the head: its form stays
            center = _center(head)
            table = np.round(ground(head, center, (30, 60)).far, 3).tolist()
            told = {
                "ear": np.round(anchors["ear"], 3).tolist(),
                "move": np.round(moves["ear"], 4).tolist(),
                "reach": round(EAR_REACH * tall, 3),
                "center": center,
                "table": table,
            }
            head.warp(_moved_by(told))
            warps.append(told)
        if names := [n for n in names if n != "ear"]:
            at = np.vstack([anchors[n] for n in names])
            move = np.vstack([np.broadcast_to(moves[n], anchors[n].shape) for n in names])
            told = {"at": at, "move": move, "pinned": head.pinned(), "reach": REACH * tall}
            told = {k: np.round(x, 5).tolist() if k != "reach" else round(x, 5) for k, x in told.items()}
            head.warp(_moved_by(told))
            warps.append(told)
        rows, edges = measure(head, drawn, sheet, turns), _profiles(head, lines, sheet, turns)
    clean = lambda rows: [{k: x for k, x in r.items() if k != "weight"} for r in rows]  # noqa: E731
    fit = {
        "sheet": v["sheet"], "turn": turns, "middle": {n: round(x, 1) for n, x in sheet["views"].items()},
        "drawn": {n: {k: t.get("box") or t["at"] for k, t in d.items()} for n, d in drawn.items()},
        "before": clean(first), "after": clean(rows), "warps": warps,
    }  # fmt: skip
    unit = sheet["unit"]
    worst = lambda rows: max(rows, key=lambda r: r["size"])  # noqa: E731
    said, wrong = [f"{n} 转了 {t:g}°" for n, t in turns.items()] + ["脸本来就对得上，没动"] * good, []
    for kind in dict.fromkeys(r["name"].split(".")[0] for r in first):
        a, b = (
            max((r["size"] for r in x if r["name"].split(".")[0] == kind), default=0) for x in (first, rows)
        )
        said.append(f"{NAMES.get(kind, kind)} 最多差 {a / unit:.0f} → {b / unit:.0f} 像素")
        if b > a + CLOSE * tall:
            wrong.append(f"{NAMES.get(kind, kind)}反而从差 {a / unit:.0f} 像素到差 {b / unit:.0f} 像素")
    after = worst(rows)
    off = lambda edges: max(np.abs(m).max() for m, _ in edges.values())  # noqa: E731
    if edge:
        said.append(f"侧脸轮廓 最多差 {off(edge):.0f} → {off(edges):.0f} 像素")
        if off(edges) > max(PROFILE * tall / unit, off(edge) + 1):
            wrong.append(f"侧脸轮廓离原画还有 {off(edges):.0f} 像素，鼻子和嘴的形状不对")
    picture = _overlay(head, rgb, views, drawn, sheet, turns)  # also where it went wrong: that shows why
    told = {"drawn": drawn, **{k: fit[k] for k in ("turn", "middle", "before", "after")}, "picture": picture}
    if not wrong:  # or there would be a head and a file that hair is read on
        head.head["fitted"] = json.dumps(warps)
        out = project_path(v["out"], root)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fit, ensure_ascii=False) + "\n", encoding="utf-8")
        told["out"] = v["out"]
    message = (
        f"{'头没挪好，已放回原样：' + '；'.join(wrong) if wrong else '头已挪好'}，"
        f"最大偏差 {worst(first)['size'] / unit:.0f} → {after['size'] / unit:.0f} 像素；" + "，".join(said)
    )
    return Result(not wrong, message, told)


NAMES = {"eye": "眼睛", "ear": "耳朵", "mouth": "嘴", "nose": "鼻尖", "chin": "下巴"}


def _overlay(head, rgb, views, drawn, sheet, turns, zoom=3):
    """The drawing with its landmarks in green, and those of the model in red."""
    panes = []
    for view, (x0, y0, x1, y1) in views.items():
        part = np.repeat(np.repeat(rgb[y0:y1, x0:x1], zoom, 0), zoom, 1) * 0.6 + 0.4
        for marks, tint, wide in (
            (head.look(view, sheet, turns.get(view, 0)), (0.9, 0.05, 0.05), 1),
            (drawn[view], (0.0, 0.55, 0.2), 2),
        ):
            for told in marks.values():
                if "at" in told:
                    x, y = told["at"]
                    lines = [(x - 4, y, x + 4, y), (x, y - 4, x, y + 4)]
                else:
                    a, b, c, d = told["box"]
                    lines = [(a, b, c, b), (a, d, c, d), (a, b, a, d), (c, b, c, d)]
                for a, b, c, d in lines:
                    p = [round((q - s) * zoom) for q, s in zip((a, b, c, d), (x0, y0, x0, y0), strict=True)]
                    part[max(p[1] - wide, 0) : p[3] + wide, max(p[0] - wide, 0) : p[2] + wide] = tint
        panes.append(part)
    tall = max(p.shape[0] for p in panes)
    return ops._picture(
        np.hstack([np.pad(p, ((0, tall - p.shape[0]), (0, 8), (0, 0)), constant_values=1) for p in panes])
    )


VIEWS_HELP = '每个头一框，设定图像素 {"front": [左, 上, 右, 下], "right": [...], "left": [...]}；right 是脸朝图左的侧面'
COLOURS_HELP = '{"hair": [x, y], "skin": [x, y]}，各点一处平涂的地方'
REGISTRY.add(
    Operation(
        id="character.face_fit",
        label="量脸挪脸",
        description="Before any hair: read eyes, ears, mouth, nose and chin off the front and the side views of the sheet, compare them with "
        "the head, find by how many degrees each side view is turned toward the face, and move the ears to where all views together put them. The face is only moved if it misses by more than 3% of the head: a small move "
        "makes it no truer and costs it its form. Fails, with the head as it was, if a landmark or the side outline of the face ends up farther off the drawing. "
        "Finds everything by itself; `features` gives a box where it cannot. Returns every miss before and after in sheet pixels, "
        "a picture (green the drawing, red the model) and a file that character.hair_read and character.hair_step use from then on.",
        params=(
            Param("sheet", "path", "设定图", required=True),
            Param("views", "str", VIEWS_HELP, required=True),
            Param("colours", "str", COLOURS_HELP, required=True),
            Param("lines", "path", "character.trace 写出的文件，提供比例和中线", default="lines.json"),
            Param("middle", "str", "侧面图的中线，不写就从鼻尖推", default="{}"),
            Param("features", "str", '认不出时给框 {"right": {"ear": [左, 上, 右, 下]}}', default="{}"),
            Param("rounds", "int", "量和挪来回几次", default=4, min=1, max=8),
            Param("out", "path", "写到哪", default="face.json"),
            Param("head", "str", "头的物体名", default="Doll.Head"),
        ),
        run=_or_as_before(_face_fit),
        effect="writes_files",
    )
)  # fmt: skip


def _told(v):
    """(strokes file, picture, face file or None)."""
    root = prefs.project_root()
    told = drawing.check(json.loads(project_path(v["strokes"], root).read_text(encoding="utf-8")))
    rgb = ops._drawing(v["sheet"])
    told["views"] = boxes(told["views"], rgb.shape)
    face = project_path(v["face"], root)
    face = json.loads(face.read_text(encoding="utf-8")) if face.is_file() else None
    return told, rgb, face


def _eyes(told, rgb, face):
    """The boxes of the eyes in every view: an iris may have the colour of the hair."""
    if face and "drawn" in face:
        return {v: [b for n, b in d.items() if n.startswith("eye")] for v, d in face["drawn"].items()}
    out, two = {}, drawing.pick(rgb, told["colours"])
    for view, (x0, y0, x1, y1) in told["views"].items():
        found = landmarks.read(rgb[y0:y1, x0:x1], two, view)
        out[view] = [
            [q + (x0 if i % 2 == 0 else y0) for i, q in enumerate(t["box"])]
            for n, t in found.items()
            if n.startswith("eye")
        ]
    return out


def _taken_apart(told, rgb, face, v):
    root = prefs.project_root()
    cuts = drawing.cut(rgb, told, _eyes(told, rgb, face))
    box = told["views"]["front"]
    middle = (face or {}).get("middle", {}).get("front", (box[0] + box[2]) / 2)
    twins = strokes.pairs(told["strokes"]["front"], middle)
    marks = (
        json.loads(project_path(v["marks"], root).read_text(encoding="utf-8"))["marks"] if v["marks"] else []
    )
    out = project_path(v["board"], root) if v["board"] else None
    picture = ops._picture(drawing.board(rgb, told, cuts, twins), out)
    return (
        cuts,
        twins,
        {
            "picture": v["board"] or picture,
            "pairs": sorted({tuple(sorted(p)) for p in twins.items()}),
            "marks": drawing.against(told, cuts, marks),
            "empty": drawing.empty(told, cuts),
        },
    )


def _hair_parts(ctx, v):
    told, rgb, face = _told(v)
    cuts, _, out = _taken_apart(told, rgb, face, v)
    out["parts"] = {n: sum(not k.startswith("-") for k in c["names"]) for n, c in cuts.items()}
    said = "，".join(f"{n} {k} 块" for n, k in out["parts"].items())
    message = f"{said}；成对 {len(out['pairs'])} 对"
    if out["marks"]:
        message += "；和手描的重合 " + "，".join(
            f"{m['view']} {m['name']} {m['same']:.0%}" for m in out["marks"]
        )
    if out["empty"]:
        lost = "、".join(f"{v} {n}" for v, n in out["empty"])
        message = (
            f"没拆成：{lost} 的笔画没落在头发上，挪笔画，或换一处点头发的颜色（colours 的 hair）。{message}"
        )
    return Result(not out["empty"], message, out)


def ground(head, center, fine=(90, 180)):
    """The head without its ears as a `solve.Skull`."""
    triangles, ear = ops._triangles([head.head]), head.ear()
    tree = ops._tree((triangles if ear is None else triangles[~ear]).reshape(-1, 3))
    middle, far = np.array(center), 2 * float(np.ptp(head.points([head.head]), axis=0).max())

    def reach(ways):
        hits = [tree.ray_cast(middle + w * far, -w, 2 * far) for w in ways]
        found = np.array([far - h[3] if h[0] else 0 for h in hits])
        return np.where(found < 0, np.nan, found)  # through the hole of an ear, out to the other side

    return solve.Skull(reach, center, fine)


def _center(head):
    """The middle of the round part of the head: as far under the crown as it is wide to both sides."""
    p = head.points([head.head])
    p = p[p[:, 2] > p[:, 2].max() - 0.75 * np.ptp(p[:, 2])]
    half = np.percentile(np.abs(p[:, 0]), 95)
    return [
        0.0,
        round(float(p[:, 1].min() + p[:, 1].max()) / 2, 3),
        round(float(p[:, 2].max() - 1.05 * half), 3),
    ]


# Shares of the height of the head.
FOLD = 0.02  # a seam that sinks in between two locks deeper than this at the root is a pleat
BACK = 10  # degrees: a side that turns back by more is seen as an S
HOVER = (
    0.03  # a point over the face with more daylight behind it than this, seen from the side, hangs in the air
)


def faults(folds, off, back, tall):
    """What is wrong with the hair although every line of the drawing is met; all in pixels but `back`, which is in
    degrees. `tall` is the height of the head."""
    told = (
        (folds, FOLD * tall, "{} 之间在根部折进去 {:.0f} 像素，侧面会露出一团黑碎片"),
        (off, HOVER * tall, "{} 的尖离脸 {:.0f} 像素，侧面露白"),
        (back, BACK, "{} 的边先弯过去又弯回来 {:.0f}°，看上去是 S 形"),
    )
    return [said.format(n, x) for rows, most, said in told for n, x in rows.items() if x > most]


def _hair_read(ctx, v):
    root = prefs.project_root()
    told, rgb, face = _told(v)
    if face is None:
        raise ValueError(f"没有 {v['face']}，先用 character.face_fit 量脸挪头")
    lines = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
    sheet = {"unit": lines["unit"], "ground": lines["ground"], "views": face["middle"]}
    if missing := set(told["views"]) - set(sheet["views"]):
        raise ValueError(f"{v['face']} 里没有 {sorted(missing)}，量脸时把这些视图也框上")
    drawing.once(told)
    head = Head(ctx, v["head"])
    cuts, twins, out = _taken_apart(told, rgb, face, v)
    if lost := drawing.unseen(told, out["empty"]):
        raise ValueError(
            f"{'、'.join(lost)} 的笔画没落在头发上，解出来的只会是墨线：看 character.hair_parts 的图，挪笔画，"
            "或换一处点头发的颜色（colours 的 hair）"
        )
    settle(ctx, v["head"], {"warps": face["warps"]})
    center = json.loads(v["center"]) if v["center"] else _center(head)
    skull = ground(head, center)
    views = {n: solve.View(n, sheet, face["turn"].get(n, 0)) for n in told["views"]}
    eyes = _eyes(told, rgb, face)["front"]
    seen = drawing.observe(told, cuts, views, skull, eyes)
    share = drawing.make_room(seen, views, skull)
    pieces, misses = drawing.fit(told, cuts, twins, views, skull, seen)
    sheets = [ops._unfolded(p, pieces)["blades"] for p in pieces.values()]
    more, back = drawing.tuck(skull, sheets, seen["skin"]), drawing.backs(sheets, center)
    share = 1 - (1 - share) * (1 - more)
    coarse = share.reshape(share.shape[0] // 3, 3, share.shape[1] // 3, 3).mean((1, 3))
    given = {"center": center, "table": np.round(coarse, 4).tolist()} if share.any() else None
    two = drawing.pick(rgb, told["colours"])
    path = project_path(v["out"], root)
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kept = {n: p for n, p in old.get("pieces", {}).items() if n not in pieces}
    style = {k: x for k, x in old.items() if k in ("skip",)} | {
        "center": center, "turn": face["turn"], "middle": face["middle"], "colours": np.round(two, 4).tolist(),
        "head": {"warps": face["warps"], "given": given}, "pieces": pieces | kept,
    }  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(style, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    settle(ctx, v["head"], style["head"])
    front = [m for m in misses if m["view"] == "front"]
    tips = [m for m in front if m["tip"] is not None]
    worst = sorted(tips, key=lambda m: -m["tip"])[:3]
    sides = [m["side"] for m in front if m["side"] is not None]
    mean = lambda values: f"平均差 {np.mean(values):.1f} 像素" if values else "一处也没露出来"  # noqa: E731
    message = (
        f"{len(pieces)} 张发片、{sum(len(s['locks']) for s in told['sheets'].values())} 束，成对 {len(out['pairs'])} 对；"
        f"正面发尖{mean([m['tip'] for m in tips])}、边{mean(sides)}"
        f"{'，最远 ' if worst else ''}{'，'.join(f'{m["lock"]} {m["tip"]:.0f}' for m in worst)}；轮廓边回弯最多 {max(back.values(), default=0):.0f}°；头在头发底下让进去最多 {(share / (1 - share) * skull.far).max() / sheet['unit']:.0f} 像素"
    )
    tall, unit = float(np.ptp(head.points([head.head])[:, 2])), sheet["unit"]
    folds, off = (
        drawing.pleated(sheets, center),
        drawing.hanging(sheets, seen, views, center, ops._triangles([head.head]).reshape(-1, 3)),
    )
    folds, off = ({n: round(x / unit, 1) for n, x in told.items()} for told in (folds, off))
    if wrong := faults(folds, off, back, tall / unit):
        message = f"配方写好了，但头发没做对：{'；'.join(wrong)}。{message}"
    return Result(
        not wrong,
        message,
        out
        | {"recipe": v["out"], "misses": misses, "folds": folds, "off": off}
        | {"back": {n: x for n, x in back.items() if x >= 3}},
    )


STROKES_HELP = (
    '笔画文件 {"views": {"front": 框, ...}, "colours": {"hair": 点, "skin": 点}, "strokes": {视图: {束名: [[x, y], ...]}}, '
    '"above": [从最上层数起], "whorl": {视图: 发旋点}, "sheets": {发片名: {"locks": [从她右边到左边], "root"?: {视图: 点}，不从发旋长出来的才写, '
    '"hidden"?: true 根压在别的束下面, "outline"?: [哪几个侧面图里它就是外轮廓]}}}'
)
PARTS = (
    Param("sheet", "path", "设定图", required=True),
    Param("strokes", "path", STROKES_HELP, required=True),
    Param("face", "path", "character.face_fit 写出的文件", default="face.json"),
    Param("marks", "path", '手描的标准答案 {"marks": [{"name", "points"}]}，给了就算重合', default=""),
    Param("board", "path", "拆件图写到哪，不写就只在结果里给", default=""),
)
REGISTRY.add(
    Operation(
        id="character.hair_parts",
        label="一束一笔拆件",
        description="Take the hair of a sheet apart along one stroke per lock and view, drawn from the root to the point. Every pixel of hair goes to "
        "the stroke it is reached from over the least ink, so there are as many parts as strokes and no splinters. A name with a dot is a tip of the lock before it "
        '("左A5.前"), 左 and 右 in front make a pair, a name that starts with "-" is no hair (flower, earring, shadow). '
        "Returns a picture (drawing, parts: twins in one colour, tips as shades of it) and, given outlines drawn by hand, how well the parts agree with them.",
        params=PARTS,
        run=_hair_parts,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_read",
        label="从图解头发",
        description="From one stroke per lock and view to a whole recipe in one go, without trying numbers: takes the drawing apart (character.hair_parts), "
        "moves the head as character.face_fit found, lets it give way where two views together put hair inside it, and solves all locks of a sheet at once from their drawn sides, "
        "points and notches in every view. Pairs share their numbers and mirror at the parting. A lock bends one way only and is widest at one place, so an S at a point cannot be written. "
        "Writes the recipe; build and check it with character.hair_step. Returns how far every point and side is from the drawing in pixels. "
        "Fails, with the recipe written all the same, where what the lines do not show is wrong: a seam folded in at the root, a point hanging in front of the face, a side that turns back.",
        params=(
            *PARTS,
            Param("lines", "path", "character.trace 写出的文件，提供比例", default="lines.json"),
            Param("out", "path", "配方写到哪；里面别的发片会留着", default="hair.json"),
            Param("center", "str", "头的圆心 [x, y, z]，不写就自己量", default=""),
            Param("head", "str", "头的物体名", default="Doll.Head"),
        ),
        run=_or_as_before(_hair_read),
        effect="writes_files",
    )
)  # fmt: skip
