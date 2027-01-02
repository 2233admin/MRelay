# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Ask a whole figure what no picture of it tells."""

from __future__ import annotations

import json

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from ..vision.ops import _mesh
from . import checks, whole


def _told(text):
    text = text.strip()
    if not text:
        return {}
    if not text.startswith("{"):
        text = project_path(text, prefs.project_root()).read_text(encoding="utf-8")
    told = json.loads(text)
    if not isinstance(told, dict):
        raise ValueError(
            "零件表是一个 JSON 对象：{零件名: {objects: [对象名，可以带 *], over: [它盖住的零件]}}"
        )
    return told


def _whole(context, p):
    told = _told(p["parts"])
    seen = [
        o for o in context.scene.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons)
    ]
    if not seen:
        raise ValueError("场景里没有会被渲染的网格")
    found, notes = whole.measured(told, {o.name: _mesh(context, o) for o in seen})
    found = [checks.found(*q) for q in found]
    wrong = checks.judged(found)
    listed = {n for q in notes.values() for n in q["objects"]}
    spare = [o.name for o in seen if o.name not in listed]
    out = {
        "passed": not wrong,
        "wrong": wrong,
        "checks": checks.row(found),
        "parts": notes,
        "unlisted": spare,
    }
    said = f"查了 {len(notes)} 件，" + (
        f"{len(wrong)} 处不合格：" + "；".join(wrong) if wrong else "都没有毛病"
    )
    if not told:
        said += "。没给零件表，只查了顶替和悬空；少件、并层、穿层要有表才查得出"
    if spare:
        said += f"。{len(spare)} 个对象没写进零件表：{'、'.join(spare[:6])}"
    return Result(True, said + "。像不像这里不查，要另外拿原画逐件比", out)


REGISTRY.add(
    Operation(
        id="asset.whole",
        label="查整个人",
        description="What a picture of the whole figure does not tell: parts on the list that are not there, two layers that are one "
        "mesh, balls and blocks that stand in for bows, petals or tassels, cloth that comes out through the cloth over it, "
        "parts that hang in the air, hands with a finger missing. Run it after every step on the whole figure and read `passed`. It does not say whether the "
        "figure looks like the drawing.",
        params=(
            Param(
                "parts",
                "str",
                "零件表，JSON 或项目里的文件。每一层布单独写一件："
                '{"外罩裙": {"objects": ["Skirt.Over"], "over": ["黑裙"]}, "花心": {"objects": ["Flower.c"], "round": true}}。'
                "objects 可以带 *；over 是它盖住的件；round 是原画里本来就圆或方；loose 是本来就不连着；on 是挂在哪一件上，只有身体不写；of 是属于哪一整件，拿下来时跟着一起下来的算一件；note 是说明。"
                "身体那一件写 fingers: 5 才会数手指，画的是连指手套就不写。不写 objects 就找和零件同名的对象：花、花.001",
                default="",
            ),
        ),
        run=_whole,
    )
)
