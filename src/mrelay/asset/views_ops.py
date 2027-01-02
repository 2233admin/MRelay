# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The first step of a head: is the sheet fit to model from."""

from __future__ import annotations

import json

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import checks, views


def _views(ctx, v):
    source, target = prefs.project_file(v["sheet"]), prefs.project_file(v["output"])
    rgb = photo.load(source)[..., :3]
    found = views.read(rgb)
    made = [checks.found(c, value, of) for c, (value, of) in views.measures(found).items()]
    wrong, tell = checks.judged(made), checks.judged(made, level=checks.TELL)
    by = {n: (m, h) for n, m, _, h in found}
    stands = views.pose(by["front"][0], by["front"][1]["neck"])
    told = {"checks": checks.row(made), "wrong": wrong, "pose": stands, "views": list(by)}
    unread = [n for n, (_, h) in by.items() if n != "back" and h["roll"] is None]
    if unread:
        tell.append(f"{'、'.join(unread)} 读不出五官，多半有头发挡着：再给一张光头的，转没转就能量了")
    if wrong:
        return Result(False, f"这张图不能拿来建模：{'；'.join(wrong)}", told)
    target.mkdir(parents=True, exist_ok=True)
    for name, picture in views.straight(rgb, found).items():
        (target / f"{name}.png").write_bytes(photo.encode_png(picture, color=True))
    (target / "views.json").write_text(json.dumps(told, ensure_ascii=False, indent=1), "utf-8")
    said = f"{len(found)} 个视图能用，已扶正、对齐到同一高度，放在 {v['output']}"
    said += f"。站姿：{stands} 姿" if stands else "。看不出 T 姿或 A 姿：只做头没关系，做身体要重画"
    return Result(True, said + "".join(f"。提醒：{q}" for q in tell), told | {"folder": str(target)})


REGISTRY.add(
    Operation(
        id="asset.views",
        label="图能不能拿来建模",
        description="The first thing to do with drawings: cuts a sheet of fixed views (front, 45 degrees, side, back, left to right, "
        "plain background, bare head) into its figures, measures whether they stand straight, look ahead and agree with each other, "
        "and writes them upright at one height. Refuses tilted or turned heads: those pictures are not for modelling.",
        params=(
            Param("sheet", "str", "项目里的四视图", required=True),
            Param("output", "str", "放清洗好的图的文件夹", required=True),
        ),
        run=_views,
        effect="writes_files",
    )
)
