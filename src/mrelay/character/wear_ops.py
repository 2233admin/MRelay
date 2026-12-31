# SPDX-License-Identifier: GPL-3.0-only
"""`character.wear`: a clothing pattern made for one body, put on another."""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..tailor import dress
from . import anatomy, body_ops, graded

ROOM = (45.0, 52.0, 60.0, 68.0)  # degrees from hanging: an A pose, and more where the sleeves need it


def _called(ctx, op, **params):
    got = REGISTRY.invoke(op, params, ctx, actor="agent")
    return got.ok, got.message, got.outputs or {}


def _posed(obj, name, points, faces, joints, angle):
    mesh = obj.data.copy()
    copy = bpy.data.objects.new(name, mesh)
    lifted, _ = anatomy.lifted(points, faces, joints, angle)
    mesh.vertices.foreach_set("co", np.asarray(lifted, np.float32).ravel())
    mesh.update()
    bpy.context.scene.collection.objects.link(copy)
    return copy


def _wear(ctx, v):
    obj, p, faces = body_ops._mesh(v["body"])
    if obj.get("mrelay_headless"):
        raise ValueError("这具身体没有头，量体会错；先用带头的整具身体穿，再接头")
    text = v["pattern"]
    if not text.strip().startswith("{"):
        text = prefs.project_file(text).read_text(encoding="utf-8")
    try:
        pattern = json.loads(text)
    except ValueError as err:
        raise ValueError(f"pattern 不是 JSON：{err}") from None
    points, joints, angle = anatomy.standing(p, faces)
    tried, best = [], None
    for lift in [a for a in ROOM if a > angle - 3] or [angle]:
        name = f"{obj.name}.{lift:.0f}"
        if name in bpy.data.objects:
            raise ValueError(f"场景里已有同名物体：{name}")
        body = _posed(obj, name, points, faces, joints, lift)
        ok, said, sizes = _called(ctx, "tailor.measure", body=body.name)
        if not ok:
            raise ValueError(said)
        told = graded.graded(pattern, sizes["size"])
        before = set(bpy.data.objects.keys())
        ok, said, out = _called(
            ctx, "tailor.dress", name=v["name"], pattern=json.dumps(told, ensure_ascii=False), body=body.name,
            detail=v["detail"], strengthen=v["strengthen"],
        )  # fmt: skip
        hits = out.get("start", {}).get("crossing_between", [])
        tried.append(f"{lift:.0f} 度：{said}" + (f"（{hits}）" if hits else ""))
        if ok:
            best = body, told, out, sizes["size"], said, lift
            break
        dress.api().clear()  # it would go on asking for the body and the pieces of this try
        for new in set(bpy.data.objects.keys()) - before | {name}:
            bpy.data.objects.remove(bpy.data.objects[new])
    if best is None:
        return Result(False, "每个角度都没摆干净。" + "；".join(tried), {"tried": tried})
    body, told, out, size, said, lift = best
    kept = Path(out["path"]).with_name("pattern.json")
    kept.write_text(json.dumps(told, ensure_ascii=False), encoding="utf-8")
    obj.hide_render = True
    obj.hide_set(True)
    text = f"量体、换算尺寸、手臂张开 {lift:.0f} 度后穿上了：{said}"
    return Result(
        True,
        text,
        {**out, "body": body.name, "arms": lift, "size": size, "pattern": str(kept), "tried": tried},
    )


REGISTRY.add(
    Operation(
        id="character.wear",
        label="换个身体穿",
        description="Put a tailor pattern made for one body on any other: measures the body, grades every length, "
        "height and line the pattern gives in plain metres by where on the body it lies, opens the arms as far as "
        "the sleeves need, and runs tailor.dress. The pattern must carry the `size` of the body it was made for. "
        "Writes the graded pattern beside dressed.blend, for tailor.solve and tailor.layer. Needs what tailor.dress needs.",
        params=(
            Param("name", "str", "这件衣服存成什么名字", required=True),
            Param(
                "pattern", "str", "tailor 的版型 JSON，或项目里 .json 文件的路径；要带 size", required=True
            ),
            Param("body", "str", "穿在哪个网格上，要带头", required=True),
            Param(
                "detail", "float", "网格间距乘多少：1.3 试穿，0.5 左右出成品", default=1.3, min=0.25, max=3.0
            ),
            Param("strengthen", "float", "布先硬几倍，和 tailor.dress 一样", default=2.0, min=1.0, max=20.0),
        ),
        run=_wear,
    )
)
