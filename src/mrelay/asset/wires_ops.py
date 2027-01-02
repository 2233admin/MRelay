# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Look at how finished heads are wired, beside one's own."""

from __future__ import annotations

import functools
import json
import math
from contextlib import contextmanager

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..blender import prefs
from ..character.ops import ASSETS
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import around, checks, eyes, given, outline, steps, walk, wires
from .ops import _folder

SIZE = 720
SMOOTH = {"SUBSURF", "MULTIRES"}


def _known():
    if not given.has("wires"):
        return {}
    told = json.loads((ASSETS / "heads" / "wires.json").read_text("utf-8"))
    return {k: q for k, q in told.items() if isinstance(q, dict)}


def _reference(told):
    """(points, faces) of a head to learn from. Game files hold triangles only: joined again, as far as it goes."""
    path = (ASSETS / "heads" / told["file"]).resolve()
    if path.suffix == ".npz":
        with np.load(path) as q:
            return q["points"].astype(float), q["faces"].tolist()
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(str(path)) as (_, target):
        target.objects = [told["object"]]
    obj, came = target.objects[0], set(bpy.data.objects) - before  # its skeleton comes along
    for o in came:
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()  # only now does it know where it stands
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.join_triangles(
            bm, faces=bm.faces, angle_face_threshold=math.radians(60),
            angle_shape_threshold=math.pi, topology_influence=1.2,
        )  # fmt: skip
        bm.verts.index_update()
        points = np.array([v.co for v in bm.verts])
        return points, [[v.index for v in f.verts] for f in bm.faces]
    finally:
        bm.free()
        used = [o.data for o in came]
        bpy.data.batch_remove([*came, *(d for d in used if d)])


@contextmanager
def _as_cage(objects):
    """The objects without their smoothing, mirrored halves included."""
    off = [m for o in objects for m in o.modifiers if m.type in SMOOTH and m.show_viewport]
    for m in off:
        m.show_viewport = False
    bpy.context.view_layer.update()
    try:
        yield bpy.context.evaluated_depsgraph_get()
    finally:
        for m in off:
            m.show_viewport = True
        bpy.context.view_layer.update()


def _smoothed(obj):
    """(points, faces) of an object as it is seen."""
    own = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh, turn = own.to_mesh(), np.array(own.matrix_world)
    points = np.array([v.co for v in mesh.vertices]).reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    faces = [list(p.vertices) for p in mesh.polygons]
    own.to_mesh_clear()
    return points, faces


@contextmanager
def _level(obj, level=2):
    """Smoothed as often as every other head while it is measured: a crease gets softer with each time."""
    kept = [(m, m.levels) for m in obj.modifiers if m.type in SMOOTH]
    try:
        for m, _ in kept:
            m.levels = level
        bpy.context.view_layer.update()
        yield
    finally:
        for m, was in kept:
            m.levels = was
        bpy.context.view_layer.update()


def mouth_depth(made, at):
    """How far the skin goes in behind the lips, in distances from eye to chin: a bag, or only a line."""
    points = made[skin(made, at)[0]][0]
    far = at["eye"][2] - at["chin"]
    there = (np.abs(points[:, 0]) < 0.5 * abs(at["eye"][0])) & (
        np.abs(points[:, 2] - at["mouth"][2]) < 0.2 * far
    )
    deep = (points[there, 1] - at["mouth"][1]) / far
    deep = deep[deep < 0.9]  # beyond it is the nape
    return float(deep.max()) if len(deep) else 0.0


def cages(objects):
    """{name: (points, faces)} as they are wired, before smoothing."""
    out = {}
    with _as_cage(objects) as graph:
        for obj in objects:
            own = obj.evaluated_get(graph)
            mesh = own.to_mesh()
            if mesh is None:
                continue
            turn = np.array(own.matrix_world)
            points = np.array([v.co for v in mesh.vertices]).reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
            out[obj.name] = points, [list(p.vertices) for p in mesh.polygons]
            own.to_mesh_clear()
    return out


def marks(home, folder, told, height, points):
    """Where eyes, nose, mouth, ears and chin of this character are drawn, in the scene; None without a face."""
    at, cards = walk._head_at(home, folder, told).get("front"), told["cards"]
    if at is None or not {"iris_L", "iris_R", "mouth"} <= set(cards):
        return None
    size, chin, _ = at
    wide = (cards["iris_L"]["at"]["x"] - cards["iris_R"]["at"]["x"]) / 2
    level = {
        q: (chin + cards[n]["at"]["z"] * size) * height for q, n in (("eye", "iris_L"), ("mouth", "mouth"))
    }
    level["nose"] = (
        (chin + cards["nose"]["at"]["z"] * size) * height
        if "nose" in cards
        else (level["eye"] + level["mouth"]) / 2
    )
    far = level["eye"] - chin * height
    out = {"chin": chin * height}
    for name, x in (("eye", wide * size * height), ("nose", 0.0), ("mouth", 0.0)):
        near = np.hypot(points[:, 0] - x, points[:, 2] - level[name]) < 0.25 * far
        out[name] = [x, float(points[near, 1].min()) if near.any() else 0.0, level[name]]
    side = np.abs(points[:, 2] - level["nose"]) < 0.4 * far
    i = np.flatnonzero(side)[np.abs(points[side, 0]).argmax()] if side.any() else 0
    out["ear"] = [abs(float(points[i, 0])), float(points[i, 1]), level["nose"] + 0.15 * far]
    return out


def _covers(points, at):
    high = np.asarray(points)[:, 2]
    slack = 0.25 * (at["eye"][2] - at["chin"])
    return high.min() < at["chin"] + slack and high.max() > at["eye"][2] - slack


def skin(made, at):
    """(name, what its wires are like) of the object that is the face: of those that
    reach from the chin to the eyes, the one with most rings, else most faces. (An eyeball is nothing but rings.)"""
    full = {n: m for n, m in made.items() if m[1] and _covers(m[0], at)}
    read = {n: wires.read(p, f, at) for n, (p, f) in (full or made).items() if f}
    best = max(read, key=lambda n: (read[n]["eye_L"] + read[n]["eye_R"] + read[n]["mouth"], read[n]["faces"]))
    return best, read[best]


def measure(home, folder, told, height, parts):
    """Everything `checks` has a gate for, of these parts, {part: objects}: [checks.found(...)]."""
    out, head, skins = [], {}, []
    for part, objects in parts.items():
        made = cages([o for o in objects if o.type == "MESH"])
        if faces := [f for _, q in made.values() for f in q]:
            out.append(checks.found("MESH_QUADS", wires.quads(faces), part))
        if steps.step_of(part) == "head":
            head |= made
            skins += objects
    if head and (at := marks(home, folder, told, height, np.concatenate([p for p, _ in head.values()]))):
        against = like_drawing(home, folder, told, head, skins, at)
        if views_of(home)[
            1
        ]:  # asset.around measures the outline then: two rulers set differently would quarrel
            against = [q for q in against if q["code"] not in OUTLINE]
        out += of_head(head, skins, at) + against
        out += of_eyes(skins)
    return out


OUTLINE = ("HEAD_WIDTH", "NECK_WIDTH", "HEAD_HIGH", "HEAD_PROFILE")


def views_of(home):
    """(folder, {view: mask}) of the cleaned views `asset.around` was given for this figure, if any."""
    kept = home / "around.json"
    if not kept.is_file():
        return "", {}
    where = json.loads(kept.read_text("utf-8")).get("views", "")
    files = {n: prefs.project_file(where) / f"{n}.png" for n in around.DRAWN}
    files = {n: f for n, f in files.items() if f.is_file()}
    if "front" not in files or "side" not in files:
        return where, {}
    return where, {n: photo.load(f)[..., 3] > 0.5 for n, f in files.items()}


def like_drawing(home, folder, told, made, objects, at):
    """What is measured on a head against the drawing of the bare head."""
    drawn, far = {}, at["eye"][2] - at["chin"]
    for side, view in walk.CLOSE.items():
        if view not in told["views"]:
            return []
        frame = told["views"][view]["frame"]
        drawn[side] = outline.of_mask(
            walk._flat(home, folder, told, view)[0] != 0,
            frame["ground"],
            told["cards"]["iris_L"]["at"]["z"] * frame["high"],
            frame["middle"],
        )
    name = skin(made, at)[0]
    shapes = walk._gathered([o for o in objects if o.name == name])[0]
    if sheet := views_of(home)[1]:  # one reference for all checks: the cleaned views, once they are given
        drawn = around.as_drawn(shapes, at["chin"], far, sheet)
    front, side = (outline.of_shape(shapes, at["chin"], far, axis) for axis in (0, 1))
    wide = outline.widths(front, drawn["front"], outline.ears(shapes, at["chin"], far, at["ear"][1]))
    out = [checks.found("NECK_WIDTH" if n == "脖子" else "HEAD_WIDTH", v, n) for n, v in wide.items()]
    out.append(checks.found("HEAD_HIGH", outline.crown(front) - outline.crown(drawn["front"])))
    guessed = ()
    if (own := outline.forehead(side)) is not None:
        out.append(checks.found("FOREHEAD", own))
    if (ahead := outline.forehead(drawn["left"])) is not None:
        out.append(checks.found("DRAWN_FOREHEAD", ahead))
        if checks.BY_CODE["DRAWN_FOREHEAD"].fails(ahead):  # not a drawing to follow there
            guessed = ("鼻根", "额头", "头顶前")
    kept = {n: v for n, v in outline.profile(side, drawn["left"]).items() if n not in guessed}
    out += [checks.found("HEAD_PROFILE", v, n) for n, v in kept.items()]
    points, faces = made[name]
    lids = wires.openings(points, faces, at)
    whites = [told["cards"].get(f"eyewhite_{q}") for q in "LR"]
    if lids["eye_L"] and lids["eye_R"] and all(whites):
        unit = told["cards"]["iris_L"]["at"]["z"]
        apart = (
            (whites[0]["at"]["x"] - whites[1]["at"]["x"]) / 2 / unit
        )  # the head may be drawn off the middle
        high = (whites[0]["at"]["z"] + whites[1]["at"]["z"]) / 2 / unit
        for q, label in (("eye_L", "左眼"), ("eye_R", "右眼")):
            rim = points[lids[q][0][1]]
            x, _, z = (rim.min(0) + rim.max(0)) / 2
            out.append(
                checks.found(
                    "EYE_PLACE", np.hypot(abs(x) / far - apart, (z - at["chin"]) / far - high), label
                )
            )
    near = {
        k: outline.unlike((drawn["front"], drawn["left"]), (np.array(q["front"]), np.array(q["left"])))
        for k, q in _faces().items()
        if k != told.get("name")
    }
    if near:
        closest = min(near, key=near.get)
        out.append(checks.found("FACE_SAME", near[closest], f"和 {closest}"))
    return out


@functools.cache
def _faces():
    """{character: {front, left}}: outlines of bare heads drawn so far, to tell a new face from a copied one."""
    file = ASSETS / "heads" / "drawn.json"
    told = json.loads(file.read_text("utf-8")) if file.is_file() else {"faces": {}}
    return {
        k: {side: [told["up"], *(np.array(e, float) for e in q[side])] for side in q}
        for k, q in told["faces"].items()
    }


def of_head(made, objects, at):
    """What is measured on a head."""
    name, lines = skin(made, at)
    face = next(o for o in objects if o.name == name)
    out = [
        checks.found("RING_EYE", lines["eye_L"], "左眼"),
        checks.found("RING_EYE", lines["eye_R"], "右眼"),
        checks.found("RING_MOUTH", lines["mouth"]),
        checks.found("CAGE_HEAVY", lines["faces"]),
        checks.found("MOUTH_SLIT", mouth_depth(made, at)),
    ]
    flaws = wires.flaws(*made[name])
    for code in ("MESH_FOLD", "MESH_EDGE3", "MESH_POLE6", "MESH_ZERO"):
        where = flaws.get(code, [])
        out.append(checks.found(code, len(where), name, where[0] if where else None))
    if any(m.type in SMOOTH and m.show_viewport for m in face.modifiers):
        with _level(face):
            long, where = wires.creases(*_smoothed(face), at)
        out.append(checks.found("EAR_CREASE", long, where=where))
    out.append(checks.found("EYE_HOLLOW", hollow([face], at)))
    out.append(checks.found("BROW_BOW", wedge([face], at)))
    if (back := eye_back(objects, at)) is not None:
        out.append(checks.found("EYE_FORWARD", back))
    return out


def wedge(objects, at):
    """How far the forehead falls back from its middle to above the eye, at the height of the brow, in distances
    from eye to chin: large, and it is the bow of a ship."""
    shapes, far = walk._gathered(objects)[0], at["eye"][2] - at["chin"]
    level = at["eye"][2] + 0.35 * far
    near = shapes[np.abs(shapes[..., 2].mean(1) - level) < 0.3 * far]
    if not len(near):
        return 0.0
    tree = BVHTree.FromPolygons(
        near.reshape(-1, 3).tolist(), np.arange(3 * len(near)).reshape(-1, 3).tolist()
    )
    front = near[..., 1].min() - far
    hits = [tree.ray_cast((x, front, level), (0, 1, 0))[0] for x in (1e-5, at["eye"][0], -at["eye"][0])]
    if None in hits:
        return 0.0
    return float((hits[1].y + hits[2].y) / 2 - hits[0].y) / far


def eye_back(objects, at):
    """How far the eye lies behind the tip of the nose, in distances from eye to chin: the nearer eye."""
    shapes, far = walk._gathered(objects)[0], at["eye"][2] - at["chin"]
    middle = shapes[
        (np.abs(shapes[..., 0]) < 0.1 * far).all(1)
        & (np.abs(shapes[..., 2] - at["nose"][2]) < 0.25 * far).all(1)
    ]
    near = shapes[np.abs(shapes[..., 2].mean(1) - at["eye"][2]) < 0.5 * far]
    if not len(middle) or not len(near):
        return None
    tree = BVHTree.FromPolygons(
        near.reshape(-1, 3).tolist(), np.arange(3 * len(near)).reshape(-1, 3).tolist()
    )
    hits = [
        tree.ray_cast((side * at["eye"][0], middle[..., 1].min() - far, at["eye"][2]), (0, 1, 0))[0]
        for side in (1, -1)
    ]
    depths = [(h.y - middle[..., 1].min()) / far for h in hits if h is not None]
    return float(min(depths)) if depths else None


EYE_PARTS = ("eyewhite", "iris", "pupil", "highlight", "lashup", "lashlow", "brow")


def eye_part(obj):
    """Which part of an eye an object was reported as, if any."""
    kind = obj.get(walk.PART, "").removesuffix("_L").removesuffix("_R")
    return kind if kind in EYE_PARTS else None


def of_eyes(objects):
    """Whether the eyes are built the way games do, from the objects reported as parts of an eye."""
    own = {}
    for obj in objects:
        if kind := eye_part(obj):
            shapes = walk._gathered([obj])[0]
            for side, label in ((1, "左眼"), (-1, "右眼")):
                here = shapes[shapes[..., 0].mean(1) * side > 0]
                if len(here):
                    own.setdefault(label, []).append((obj.get(eyes.MADE) or kind, here))
    out = []
    for label, parts in own.items():
        iris = [s.reshape(-1, 3) for kind, s in parts if kind in ("iris", "pupil")]
        if iris:
            out.append(checks.found("IRIS_CARVED", eyes.carved(np.concatenate(iris)), label))
        out.append(checks.found("EYE_HEAVY", float(sum(len(s) for _, s in parts)), label))
    return out


def hollow(objects, at):
    """`wires.sunk` of a face as it is seen, smoothed, over the middle and the outer part of the eyes."""
    shapes = walk._gathered(objects)[0]
    shapes = shapes[np.abs(shapes[..., 2].mean(1) - at["eye"][2]) < at["eye"][2] - at["chin"]]
    if not len(shapes):
        return 0.0
    tree = BVHTree.FromPolygons(
        shapes.reshape(-1, 3).tolist(), np.arange(3 * len(shapes)).reshape(-1, 3).tolist()
    )
    far, found = at["eye"][2] - at["chin"], []
    up = np.linspace(-0.35, 0.65, 21)
    for x in (0.7, 1.0, 1.3, -0.7, -1.0, -1.3):
        hits = [
            tree.ray_cast((x * at["eye"][0], at["eye"][1] - far, at["eye"][2] + q * far), (0, 1, 0))[0]
            for q in up
        ]
        there = [(q, h.y / far) for q, h in zip(up, hits, strict=True) if h is not None]
        if len(there) > 15:
            found.append(wires.sunk(*np.array(there).T))
    return max(found) if found else 0.0


def _smooth(objects, at, spot="head"):
    """The head, or a place on it, as it is seen, above in clay, below under stripes: where they kink, the skin has a dent or a fold."""
    far = at["eye"][2] - at["chin"]
    figure = walk._gathered(objects)
    size = wires.SPOTS[spot] * far
    if spot == "head":
        keep = np.abs(figure[0][..., 2].mean(1) - at["eye"][2] - 0.2 * far) < 1.6 * far
    else:
        keep = np.linalg.norm(figure[0].mean(1) - at[spot], axis=1) < 1.1 * size
    figure = [q[keep] for q in figure]
    shapes, clay = figure[0], np.full((len(figure[0]), 3), 0.8)
    turn = np.cross(shapes[:, 1] - shapes[:, 0], shapes[:, 2] - shapes[:, 0])
    turn /= np.linalg.norm(turn, axis=1)[:, None] + 1e-15
    middle = (
        at[spot]
        if spot != "head"
        else (0, float(shapes[..., 1].min() + 1.25 * far), at["eye"][2] + 0.2 * far)
    )
    frame = (*middle, SIZE / size, SIZE, SIZE)
    seen = walk._seen([shapes, clay, *figure[2:]], frame)
    stripe = 0.5 + 0.45 * np.sin(14 * turn[:, 2])
    under = [
        np.where((t >= 0)[..., None], stripe[t][..., None], 0.96).repeat(3, 2)[..., :3] for t in seen["top"]
    ]
    return np.concatenate([np.concatenate(seen["clay"], 1), np.concatenate(under, 1)], 0)


def _figure(parts):
    """What `walk._seen` takes, of [(points, faces)]."""
    shapes, edges, things = [], [], []
    for number, (points, faces) in enumerate(parts):
        for face in faces:
            for i in range(1, len(face) - 1):
                shapes.append(points[[face[0], face[i], face[i + 1]]])
                edges.append((i == 1, True, i == len(face) - 2))
                things.append(number)
    shapes = np.array(shapes)
    return shapes, np.full((len(shapes), 3), 0.8), np.array(things), np.array(edges)


def _row(parts, at, spot):
    """Four views of a place on a head, clay with its wires, in windows of the same size for the face."""
    far = at["eye"][2] - at["chin"]
    middle = [0, 0, at["eye"][2] + 0.2 * far] if spot == "head" else at[spot]
    shapes, *rest = _figure(parts)
    if spot == "head":
        keep = np.abs(shapes[..., 2].mean(1) - middle[2]) < 1.6 * far
        middle[1] = float(shapes[keep][..., 1].min() + 1.25 * far) if keep.any() else 0.0
    else:  # what lies in front of it from the side would hide it
        keep = np.linalg.norm(shapes.mean(1) - middle, axis=1) < 1.1 * wires.SPOTS[spot] * far
    figure = [q[keep] for q in (shapes, *rest)]
    if not len(figure[0]):
        return np.full((SIZE, 4 * SIZE, 3), 0.96)
    seen = walk._seen(figure, (*middle, SIZE / (wires.SPOTS[spot] * far), SIZE, SIZE))
    return np.concatenate(
        [np.where(w[..., None], 0.12, c) for w, c in zip(seen["wires"], seen["clay"], strict=True)], 1
    )


def _wires(ctx, v):
    spots = [q.strip() for q in v["at"].split(",") if q.strip()]
    if strange := [q for q in spots if q not in wires.SPOTS]:
        raise ValueError(f"at 里没有 {'、'.join(strange)}；有 {'、'.join(wires.SPOTS)}")
    home = _folder(v["name"]) if v["name"] else prefs.project_root() / "references"
    state = json.loads((home / "walk.json").read_text("utf-8")) if (home / "walk.json").is_file() else {}
    kind = state.get("kind", "anime")
    known = {k: (q, *_reference(q)) for k, q in _known().items() if kind == "anime" or "object" not in q}
    counts = {k: {"faces": len(f), "label": q["label"]} for k, (q, _, f) in known.items()}
    for k, (q, p, f) in known.items():
        counts[k] |= wires.read(
            p, f, q
        )  # of a game file fewer than it had: not every triangle finds its partner
    mine, at, out = {}, None, {"references": counts}
    if v["name"] and state:
        folder, told = walk._pack(state["pack"])
        have = walk._tagged()[0]
        objects = [o for p in have for o in have[p] if steps.step_of(p) == "head" and walk.COVER not in o]
        mine = cages(objects)
        if mine:
            at = marks(home, folder, told, state["height"], np.concatenate([p for p, _ in mine.values()]))
    if not known and not at:
        raise ValueError("还没有自己的头可看：先用 asset.walk 的 made 报上")
    said = (
        "上面几排是参考，看环线怎么绕、哪里密哪里疏、几条线在哪里并成一条；只学走法，形状照原画"
        if known
        else "自己的头"
    )
    if at and given.has("checks"):
        out["face"], out["mine"] = skin(mine, at)
        found = [checks.found("MESH_QUADS", out["mine"]["quads"]), *of_head(mine, objects, at)]
        found += like_drawing(home, folder, told, mine, objects, at)
        found += of_eyes(objects)
        out["checks"] = checks.row(found)
        out["wrong"] = checks.judged(found, kind)
        said += f"。最下面是自己的：{out['mine']['faces']} 面，左眼 {out['mine']['eye_L']} 圈，右眼 {out['mine']['eye_R']} 圈，嘴 {out['mine']['mouth']} 圈"
        said += f"。{'；'.join(out['wrong'])}" if out["wrong"] else ""
        said += "".join(f"。提醒：{q}" for q in checks.judged(found, kind, checks.TELL))
    folder = home / "wires"
    folder.mkdir(parents=True, exist_ok=True)
    out["pictures"] = {}
    for spot in spots:
        rows = [_row([(p, f)], q, spot) for q, p, f in known.values()]
        if at:
            rows.append(_row(list(mine.values()), at, spot))
        file = folder / f"{spot}.png"
        file.write_bytes(photo.encode_png(np.concatenate(rows, 0), color=True))
        out["pictures"][spot] = str(file)
    if at:
        file = folder / "smooth.png"
        file.write_bytes(photo.encode_png(_smooth(objects, at), color=True))
        out["pictures"]["smooth"] = str(file)
        if "ear" in spots:
            file = folder / "smooth_ear.png"
            file.write_bytes(photo.encode_png(_smooth(objects, at, "ear"), color=True))
            out["pictures"]["smooth_ear"] = str(file)
        said += "。smooth.png 下排的条纹照坑和褶：条纹平顺就平顺，打结的地方要修"
    return Result(True, said, out)


REGISTRY.add(
    Operation(
        id="asset.wires",
        label="看布线",
        description="How finished heads are wired, close up, from front, left, back and three-quarter: a realistic one (all quads, ear "
        "and lips in full) and game faces (few faces, ears and mouth simplified, shown with triangles joined again). References "
        "to learn the edge flow from, not meshes to start from. With the name of an asset in `asset.walk`, its own head is the "
        "last row; `smooth.png` shows it smoothed, in clay and under stripes that kink at every dent and fold; the closed rings round its eyes and mouth are counted. Use it before a head is built and after "
        "the first cage.",
        params=(
            Param("name", "str", "资产名；空着只看参考", default=""),
            Param("at", "str", "看哪里：head、eye、nose、mouth、ear，用逗号隔开", default="head,eye,mouth"),
        ),
        run=_wires,
        effect="writes_files",
    )
)
