# SPDX-License-Identifier: GPL-3.0-only
"""Look at how finished heads are wired, beside one's own."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager

import bmesh
import bpy
import numpy as np

from ..blender import prefs
from ..character.ops import ASSETS
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import steps, walk, wires
from .ops import _folder

SIZE = 720
CAGE = 3000  # faces of a head while it is being shaped
SMOOTH = {"SUBSURF", "MULTIRES"}


def _known():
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


def skin(made, at):
    """(name, what its wires are like) of the object that is the face: the one with most rings, else most faces."""
    read = {n: wires.read(p, f, at) for n, (p, f) in made.items() if f}
    best = max(read, key=lambda n: (read[n]["eye_L"] + read[n]["eye_R"] + read[n]["mouth"], read[n]["faces"]))
    return best, read[best]


def wrong(home, folder, told, height, parts):
    """What is wrong with the wires of these parts, {part: objects}, in words: too few quads, and for the head no
    rings round the eyes and the mouth."""
    out, head = [], {}
    for part, objects in parts.items():
        made = cages([o for o in objects if o.type == "MESH"])
        faces = [f for _, q in made.values() for f in q]
        if faces and wires.quads(faces) < wires.QUADS:
            out.append(f"{part} 的四边面只占 {wires.quads(faces):.0%}，要 {wires.QUADS:.0%} 以上")
        if steps.step_of(part) == "head":
            head |= made
    if head and (at := marks(home, folder, told, height, np.concatenate([p for p, _ in head.values()]))):
        out += [q for q in wires.wrong(skin(head, at)[1]) if q not in out and "四边面" not in q]
    return out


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
    known = {k: (q, *_reference(q)) for k, q in _known().items()}
    counts = {k: {"faces": len(f), "label": q["label"]} for k, (q, _, f) in known.items()}
    for k, (q, p, f) in known.items():
        counts[k] |= wires.read(
            p, f, q
        )  # of a game file fewer than it had: not every triangle finds its partner
    mine, at, out = {}, None, {"references": counts}
    home = _folder(v["name"]) if v["name"] else prefs.project_root() / "references"
    if v["name"] and (home / "walk.json").is_file():
        state = json.loads((home / "walk.json").read_text("utf-8"))
        folder, told = walk._pack(state["pack"])
        have = walk._tagged()[0]
        objects = [o for p in have for o in have[p] if steps.step_of(p) == "head" and walk.COVER not in o]
        mine = cages(objects)
        if mine:
            at = marks(home, folder, told, state["height"], np.concatenate([p for p, _ in mine.values()]))
    said = "上面几排是参考，看环线怎么绕、哪里密哪里疏、几条线在哪里并成一条；只学走法，形状照原画"
    if at:
        out["face"], out["mine"] = skin(mine, at)
        out["wrong"] = wires.wrong(out["mine"])
        said += f"。最下面是自己的：{out['mine']['faces']} 面，左眼 {out['mine']['eye_L']} 圈，右眼 {out['mine']['eye_R']} 圈，嘴 {out['mine']['mouth']} 圈"
        said += f"。{'；'.join(out['wrong'])}" if out["wrong"] else ""
        if wires.heavy(out["mine"], CAGE):
            said += f"。调形状时先用 {CAGE} 面以内的，顺滑交给细分修改器"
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
    return Result(True, said, out)


REGISTRY.add(
    Operation(
        id="asset.wires",
        label="看布线",
        description="How finished heads are wired, close up, from front, left, back and three-quarter: a realistic one (all quads, ear "
        "and lips in full) and game faces (few faces, ears and mouth simplified, shown with triangles joined again). References "
        "to learn the edge flow from, not meshes to start from. With the name of an asset in `asset.walk`, its own head is the "
        "last row, and the closed rings round its eyes and mouth are counted. Use it before a head is built and after "
        "the first cage.",
        params=(
            Param("name", "str", "资产名；空着只看参考", default=""),
            Param("at", "str", "看哪里：head、eye、nose、mouth、ear，用逗号隔开", default="head,eye,mouth"),
        ),
        run=_wires,
        effect="writes_files",
    )
)
