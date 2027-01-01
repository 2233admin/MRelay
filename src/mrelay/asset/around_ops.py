# SPDX-License-Identifier: GPL-3.0-only
"""The head of a figure in the making, measured from all round."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import around, checks, eyes, steps, walk, wires_ops
from .eyes_ops import _folder


def _around(ctx, v):
    home = _folder(v["name"])
    if not (home / "walk.json").is_file():
        raise ValueError("先用 asset.cover 开工，并用 asset.walk 的 made 报上头")
    where = prefs.project_file(v["views"])
    files = {n: where / f"{n}.png" for n in around.DRAWN if (where / f"{n}.png").is_file()}
    if "front" not in files or "side" not in files:
        raise ValueError(f"{v['views']} 里要有 front.png 和 side.png：先用 asset.views 清洗四视图")
    masks = {n: photo.load(f)[..., 3] > 0.5 for n, f in files.items()}
    state = json.loads((home / "walk.json").read_text("utf-8"))
    folder, told = walk._pack(state["pack"])
    have = walk._tagged()[0]
    heads = [o for p in have for o in have[p] if steps.step_of(p) == "head" and walk.COVER not in o]
    made = wires_ops.cages([o for o in heads if eyes.MADE not in o])
    at = made and wires_ops.marks(
        home, folder, told, state["height"], np.concatenate([p for p, _ in made.values()])
    )
    if not at:
        raise ValueError("还没有头，或者素材包里没有标出眼睛和嘴")
    shapes = walk._gathered([bpy.data.objects[wires_ops.skin(made, at)[0]]])[0]
    family = None
    if v["family"]:
        with np.load(prefs.project_file(v["family"])) as kept:
            family = kept["relief"].astype(float)
        if len(family) < 10 or family.shape[1:] != (len(around.PLACES), around.GRID, around.GRID):
            raise ValueError("成品头的文件不对：要 10 颗以上，由 around.relief 量出来，键名 relief")
    measured, views = around.measures(shapes, at["chin"], at["eye"][2] - at["chin"], masks, family)
    found = [checks.found(*q) for q in measured]
    wrong, tell = checks.judged(found), checks.judged(found, level=checks.TELL)
    image = home / "around.png"
    image.write_bytes(photo.encode_png(around.picture(views).astype(np.float32), color=True))
    told = {"checks": checks.row(found), "wrong": wrong, "tell": tell, "image": str(image)}
    told["turn"] = views["turn"]["turn"] if "turn" in views else None
    said = f"绕头量了 {len(found)} 项，" + (f"{len(wrong)} 项不过：{'；'.join(wrong)}" if wrong else "都过了")
    said += "".join(f"。提醒：{q}" for q in tell)
    return Result(True, said + ("" if v["family"] else "。没给成品头的文件，脸上的凹凸没查"), told)


REGISTRY.add(
    Operation(
        id="asset.around",
        label="绕头一圈检查",
        description="Measures the head from all round without anyone looking: its polygons against the cleaned front, 45 degree, "
        "side and back views, the neck's lines in each, left against right from eight directions level, from above and from "
        "below, and, given a file of finished heads, every dent and bulge of the face from nine places. Run it after each "
        "change to the head; the picture shows the outlines, blue as drawn, red as made.",
        params=(
            Param("name", "str", "人物名，和 asset.cover 里一样", required=True),
            Param("views", "str", "asset.views 放清洗好的图的文件夹", required=True),
            Param("family", "str", "成品头的起伏（npz，键 relief），没有就空着", default=""),
        ),
        run=_around,
        effect="writes_files",
    )
)
