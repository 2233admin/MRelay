# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Cut a model like a loaf: the true outline at chosen places, over other parts, references or an earlier moment."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import moments, steps, walk, wires_ops
from .ops import _folder

PANE = 560
MINE, REST, KNOWN, BEFORE = (0.05, 0.05, 0.05), (0.72, 0.72, 0.72), (0.25, 0.5, 0.95), (0.95, 0.5, 0.1)


def cut(triangles, axis, at):
    """Where a plane across `axis` meets the triangles: (n, 2, 2), in the two other directions."""
    away = triangles[..., axis] - at
    away = np.where(away == 0, 1e-12, away)
    hit = (away > 0).any(1) & (away < 0).any(1)
    triangles, away = triangles[hit], away[hit]
    if not len(triangles):
        return np.empty((0, 2, 2))
    a, b = np.arange(3), (np.arange(3) + 1) % 3
    share = away[:, a] / (away[:, a] - away[:, b] + (away[:, a] == away[:, b]))
    crossing = (away[:, a] > 0) != (away[:, b] > 0)
    points = triangles[:, a] + (triangles[:, b] - triangles[:, a]) * share[..., None]
    return points[crossing].reshape(-1, 2, 3)[..., [q for q in range(3) if q != axis]]


def draw(pane, lines, middle, scale, colour, wide=1):
    """Draws the lines of a cut into a square picture."""
    if not len(lines):
        return
    size = len(pane)
    ends = (lines - middle) * scale * [1, -1] + size / 2
    ends = ends[(np.abs(ends - size / 2) < 2 * size).all((1, 2))]
    if not len(ends):
        return
    steps_ = int(np.abs(ends[:, 1] - ends[:, 0]).max()) * 2 + 2
    for share in np.linspace(0, 1, min(steps_, 600)):
        x, y = np.round(ends[:, 0] + (ends[:, 1] - ends[:, 0]) * share).astype(int).T
        for dx in range(wide):
            for dy in range(wide):
                good = (x + dx >= 0) & (x + dx < size) & (y + dy >= 0) & (y + dy < size)
                pane[y[good] + dy, x[good] + dx] = colour


def _head(marks):
    """[(name, axis, where, turned round)] worth looking at on a head, in distances from eye to chin."""
    eye, far = marks["eye"], marks["eye"][2] - marks["chin"]
    return [
        ("brow", 2, eye[2] + 0.35 * far),
        ("eye", 2, eye[2]),
        ("nose", 2, marks["nose"][2]),
        ("mouth", 2, marks["mouth"][2]),
        ("jaw", 2, marks["chin"] + 0.15 * far),
        ("middle", 0, 0.001 * far),
        ("eye side", 0, abs(eye[0])),
        ("ear side", 0, 1.7 * abs(eye[0])),
    ]


def _even(shapes):
    low, high = shapes.reshape(-1, 3).min(0), shapes.reshape(-1, 3).max(0)
    up = [(f"{q:.0%} up", 2, low[2] + q * (high[2] - low[2])) for q in (0.9, 0.7, 0.5, 0.3, 0.1)]
    return [
        *up,
        ("middle", 0, (low[0] + high[0]) / 2 + 1e-5),
        *((n, 0, low[0] + q * (high[0] - low[0])) for n, q in (("right", 0.2), ("left", 0.8))),
    ]


def _past(home, number, parts):
    """The triangles of these parts at a moment of the history."""
    row, out = moments.find(moments.read(home), number), []
    for part in parts:
        if part not in row["parts"]:
            continue
        with bpy.data.libraries.load(str(home / moments.FOLDER / f"{part}-{row['parts'][part]}.blend")) as (
            s,
            t,
        ):
            t.objects = list(s.objects)
        came = list(t.objects)
        for obj in came:
            bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        out.append(walk._gathered([o for o in came if o.get(walk.PART) == part])[0])
        for obj in came:
            walk._drop(obj)
    return np.concatenate(out) if out else np.empty((0, 3, 3))


def _section(ctx, v):
    home = _folder(v["name"])
    path = home / "walk.json"
    if not path.is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    state = json.loads(path.read_text("utf-8"))
    folder, told = walk._pack(state["pack"])
    have = walk._tagged()[0]
    parts = [p.strip() for p in v["parts"].split(",") if p.strip()] or [
        p for p in have if steps.step_of(p) == "head"
    ]
    if lost := [p for p in parts if p not in have]:
        raise ValueError(f"场景里没有 {'、'.join(lost)}；有 {'、'.join(have)}")
    objects = [o for p in parts for o in have[p] if not o.hide_render]
    shapes = walk._gathered(objects)[0]
    others = [o for p in have if p not in parts for o in have[p] if not o.hide_render]
    layers = [(walk._gathered(others)[0], REST, 1)] if others else []
    at, known = None, []
    if all(steps.step_of(p) == "head" for p in parts):
        cages = wires_ops.cages([o for o in objects if o.type == "MESH"])
        at = wires_ops.marks(
            home, folder, told, state["height"], np.concatenate([p for p, _ in cages.values()])
        )
    if at:
        far = at["eye"][2] - at["chin"]
        for key, mark in wires_ops._known().items():
            if (state.get("kind", "anime") == "anime") != ("object" in mark):
                continue
            points, faces = wires_ops._reference(mark)
            corners = wires_ops._figure([(points, faces)])[0]
            # the same distance from eye to chin, the tip of the nose in the same place
            tip = corners[(np.abs(corners[..., 0]) < 0.1 * (mark["eye"][2] - mark["chin"])).all(1)]
            tip = tip[np.abs(tip[..., 2].mean(1) - mark["nose"][2]) < 0.25 * (mark["eye"][2] - mark["chin"])]
            scale = far / (mark["eye"][2] - mark["chin"])
            known.append((key, corners * scale, tip[..., 1].min() * scale, mark["chin"] * scale))
        mine = shapes[(np.abs(shapes[..., 0]) < 0.1 * far).all(1)]
        mine = mine[np.abs(mine[..., 2].mean(1) - at["nose"][2]) < 0.25 * far][..., 1].min()
        for _, corners, tip, chin in known:
            layers.append((corners - [0, tip - mine, chin - at["chin"]], KNOWN, 1))
    if v["against"]:
        layers.append((_past(home, v["against"], parts), BEFORE, 2))
    layers.append((shapes, MINE, 2))
    places = _head(at) if at else _even(shapes)
    low, high = shapes.reshape(-1, 3).min(0), shapes.reshape(-1, 3).max(0)
    if at:  # not the neck
        low[2], high[2] = at["chin"] - 0.3 * far, max(high[2], at["chin"])
    panes, sizes = [], {}
    for name, axis, where in places:
        rest = [q for q in range(3) if q != axis]
        pane = np.full((PANE, PANE, 3), 0.97)
        middle, scale = (low + high)[rest] / 2, 0.86 * PANE / max((high - low)[rest].max(), 1e-9)
        for corners, colour, wide in layers:
            draw(pane, cut(corners, axis, where), middle, scale, colour, wide)
        photo.write(pane, 10, 10, name.upper(), colour=(0.3, 0.3, 0.3))
        panes.append(pane)
        found = cut(shapes, axis, where).reshape(-1, 2)
        if len(found):
            sizes[name] = [round(float(q), 4) for q in np.ptp(found, 0)]
    rows = [np.concatenate(panes[i : i + 4], 1) for i in range(0, len(panes), 4)]
    file = home / "sections"
    file.mkdir(exist_ok=True)
    file = file / f"{'_'.join(parts)[:60]}.png"
    file.write_bytes(photo.encode_png(np.concatenate(rows, 0), color=True))
    said = "黑线是自己，灰线是旁边的零件"
    said += "，蓝线是参考脸，按眼睛到下巴的距离对齐，只看转折在哪" if known else ""
    said += f"，橙线是时间轴第 {v['against']} 步" if v["against"] else ""
    return Result(True, said, {"picture": str(file), "sizes": sizes})


REGISTRY.add(
    Operation(
        id="asset.section",
        label="截面分析",
        description="Cuts parts through at eight places and draws the true outlines: what shading hides, such as a flat cheek, a dent, a "
        "wall too thin, a lock that runs into the head. On a head at brow, eye, nose, mouth, jaw and along it, over "
        "finished faces; on other parts at even distances, over what lies beside them. `against` lays an earlier moment under it.",
        params=(
            Param("name", "str", "资产名", required=True),
            Param("parts", "str", "哪几件，用逗号隔开；空着看头", default=""),
            Param("against", "int", "和时间轴第几步比，0 不比", default=0, min=0),
        ),
        run=_section,
        effect="writes_files",
    )
)
