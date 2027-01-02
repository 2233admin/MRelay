# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Tell in metres where the parts of a figure ought to be."""

from __future__ import annotations

import json

import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision.ops import _mesh
from . import place, whole
from .whole_ops import _told


def _boxes(text):
    """{turn: {part: box}} from {part: {turn: box}}."""
    out = {}
    for part, seen in _told(text).items():
        for turn, box in seen.items():
            box = [float(v) for v in box]
            if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f"{part} 在 {turn} 度的框不对：要写 [左, 上, 右, 下]")
            out.setdefault(float(turn), {})[part] = box
    if not out:
        raise ValueError("一个框都没有")
    return out


def _joined(meshes):
    at = np.cumsum([0] + [len(p) for p, _ in meshes])
    return np.concatenate([p for p, _ in meshes]), np.concatenate(
        [np.asarray(t) + k for (_, t), k in zip(meshes, at, strict=False)]
    )


def _parts(context, told):
    """({part: (points, triangles)} of what gets rendered, the list as `whole.listed`)."""
    meshes = {
        o.name: _mesh(context, o)
        for o in context.scene.objects
        if o.type == "MESH" and not o.hide_render and len(o.data.polygons)
    }
    if not meshes:
        raise ValueError("场景里没有会被渲染的网格")
    listed = whole.listed(_told(told), list(meshes))
    return {n: _joined([meshes[o] for o in q["objects"]]) for n, q in listed.items() if q["objects"]}, listed


def _place(context, p):
    parts, _ = _parts(context, p["parts"])
    drawn = _boxes(p["boxes"])
    unknown = sorted({n for boxes in drawn.values() for n in boxes} - set(parts))
    drawn = {t: {n: b for n, b in boxes.items() if n in parts} for t, boxes in drawn.items()}
    askew = {float(t): {n: float(v) for n, v in q.items()} for t, q in _told(p["askew"]).items()}
    found, note = place.moves(drawn, parts, askew)
    out = {"parts": found, **note, "unknown": unknown}
    if p["path"]:
        path = prefs.project_file(p["path"])
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        out["path"] = str(path)
    sure = [n for n, q in found.items() if any(v is not None for v in q["move"])]
    worst = [f"{n} {[None if v is None else round(v * 1000) for v in found[n]['move']]}" for n in sure[:8]]
    said = f"{len(found)} 件里 {len(sure)} 件量出了该挪多少（毫米，x y z）：" + "；".join(worst)
    said += f"。其余 {len(found) - len(sure)} 件的两条边要的距离不一样，是大小或形状不同，看 larger"
    if note["missing"]:
        said += f"。画里看得见、模型上看不见的有 {len(note['missing'])} 处"
    for turn, told in note["turned"].items():
        angles = sorted(set(told.values()))
        said += f"。{turn:g} 度那张图里 {len(told)} 件其实是按 {angles} 度画的：{'、'.join(told)}"
    return Result(True, said, out)


REGISTRY.add(
    Operation(
        id="asset.place",
        label="零件该挪多少",
        description="Turns boxes marked in the drawing into metres: how far every part of the figure has to move, and how much "
        "larger it is drawn. Mark the boxes yourself, looking at the drawing cut into views and enlarged four times; leave out "
        "what you cannot tell. A drawn side view is often not in profile all over: pairs (左/右, .L/.R) tell at which turn "
        "they are drawn, and are reckoned with by themselves; say by `askew` what hangs beside them. Move a part by `move` and ask again; None means that no view tells it.",
        params=(
            Param(
                "boxes",
                "str",
                '原画里每件露出来的那部分的框，JSON 或项目里的文件：{"头花": {"0": [左, 上, 右, 下], "90": [...]}}。'
                "像素坐标，左上角是 0,0；0 是正面，90 是角色左侧，180 背面，270 角色右侧。",
            ),
            Param("parts", "str", "零件表，和 asset.whole 的一样。不写就一个对象算一件", default=""),
            Param(
                "askew",
                "str",
                '哪些没有左右成对的零件也不是按那张图的角度画的：{"90": {"腰间流苏": 48}}。数字照结果里 turned 的写',
                default="",
            ),
            Param("path", "str", "把结果存成项目里的哪个 JSON；不写就不存", default=""),
        ),
        run=_place,
    )
)
