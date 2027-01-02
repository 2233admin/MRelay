# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Tell in metres where the outline of a figure leaves the drawn one."""

from __future__ import annotations

import json

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import rim, views
from .place_ops import _parts

WORST = 8


def _rim(context, p):
    turns = [float(t) for t in p["turns"].split(",")]
    found = views.figures(photo.load(prefs.project_file(p["path"]))[..., :3])
    if len(found) != len(turns):
        raise ValueError(f"图上有 {len(found)} 个人，turns 里写了 {len(turns)} 个角度，要一样多")
    parts, _ = _parts(context, p["parts"])
    got, mean = rim.gaps({t: m for t, (m, _) in zip(turns, found, strict=True)}, parts)
    out = {"views": {f"{t:g}": q for t, q in got.items()}, "mean": {f"{t:g}": q for t, q in mean.items()}}
    if p["out"]:
        path = prefs.project_file(p["out"])
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        out["path"] = str(path)
    far = [
        (abs(v), f"{t:g} 度离地 {q[0] * 1000:.0f} {side} {v * 1000:+.0f}（{n}）")
        for t, view in got.items()
        for q in view["sides"]
        for side, v, n in (("左边", q[1], q[3]), ("右边", q[2], q[4]))
    ]
    said = "外轮廓平均差（毫米）：" + "，".join(f"{t:g} 度 {v * 1000:.1f}" for t, v in mean.items())
    said += "。差得最多的，正数是画里更靠外：" + "；".join(
        s for _, s in sorted(far, key=lambda q: -q[0])[:WORST]
    )
    return Result(True, said, out)


REGISTRY.add(
    Operation(
        id="asset.rim",
        label="外轮廓差多少",
        description="Measures, all the way up in every view, how far the outline of the figure lies inside or outside the "
        "drawn one, in metres, and names the part that makes the outline there. Change the shape of that part, look at the "
        "picture, and ask again; what lies inside the outline it does not see.",
        params=(
            Param(
                "path", "str", "原画：几个视图从左到右排在一张图上，互相不碰，背景是一种颜色", required=True
            ),
            Param(
                "turns",
                "str",
                "各视图从哪边看：0 正面，90 角色左侧，180 背面，270 角色右侧",
                default="0,90,180,270",
            ),
            Param("parts", "str", "零件表，和 asset.whole 的一样。不写就一个对象算一件", default=""),
            Param("out", "str", "把全部的数存成项目里的哪个 JSON；不写就不存", default=""),
        ),
        run=_rim,
    )
)
