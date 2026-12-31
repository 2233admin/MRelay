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


def _off_axis(points, level):
    """How far in front of (-) or behind the line x = y = 0 the waist is: a pattern lays its pieces round that line."""
    tall = np.ptp(points[:, 2])
    near = points[(abs(points[:, 2] - level) < 0.01 * tall) & (abs(points[:, 0]) < 0.03 * tall)]
    if not len(near):
        raise ValueError("腰的高度上没找到身体，先看 tailor.measure 量得对不对")
    return float(near[:, 1].min() + near[:, 1].max()) / 2


def _posed(name, points, faces, joints, angle):
    lifted, _ = anatomy.lifted(points, faces, joints, angle)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(lifted).tolist(), [], faces.tolist())
    body = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(body)
    return body


def _wear(ctx, v):
    obj, p, faces = body_ops._mesh(v["body"])
    p, faces, bare = anatomy.headed(*anatomy.welded(p, faces))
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
        body = _posed(name, points, faces, joints, lift)
        ok, said, sizes = _called(ctx, "tailor.measure", body=body.name)
        if not ok:
            raise ValueError(said)
        off = _off_axis(dress.world(body), sizes["size"]["waist height"])
        body.location.y -= off
        ctx.view_layer.update()
        told = graded.graded(pattern, sizes["size"])
        before = set(bpy.data.objects.keys())
        ok, said, out = _called(
            ctx, "tailor.dress", name=v["name"], pattern=json.dumps(told, ensure_ascii=False), body=body.name,
            detail=v["detail"], strengthen=v["strengthen"],
        )  # fmt: skip
        hits = out.get("start", {}).get("crossing_between", [])
        tried.append(f"{lift:.0f} 度：{said}" + (f"（{hits}）" if hits else ""))
        if ok:
            best = body, told, out, sizes["size"], said, lift, off
            break
        dress.api().clear()  # it would go on asking for the body and the pieces of this try
        for new in set(bpy.data.objects.keys()) - before | {name}:
            bpy.data.objects.remove(bpy.data.objects[new])
    if best is None:
        return Result(False, "每个角度都没摆干净。" + "；".join(tried), {"tried": tried})
    body, told, out, size, said, lift, off = best
    kept = Path(out["path"]).with_name("pattern.json")
    kept.write_text(json.dumps(told, ensure_ascii=False), encoding="utf-8")
    obj.hide_render = True
    obj.hide_set(True)
    text = f"量体、换算尺寸、手臂张开 {lift:.0f} 度后穿上了：{said}；身体前后挪了 {-off * 100:.1f} 厘米，好让腰在中轴上"
    return Result(
        True,
        text,
        {
            **out,
            "body": body.name,
            "arms": lift,
            "moved": [0.0, -off, 0.0],
            "stand_in_head": bare,
            "size": size,
            "pattern": str(kept),
            "tried": tried,
        },
    )


REGISTRY.add(
    Operation(
        id="character.wear",
        label="换个身体穿",
        description="Put a tailor pattern made for one body on any other: measures the body, grades every length, "
        "height and line the pattern gives in plain metres by where on the body it lies, opens the arms as far as "
        "the sleeves need, stands the waist on the axis (`moved` tells by how much), and runs tailor.dress. The pattern must carry the `size` of the body it was made for. "
        "Writes the graded pattern beside dressed.blend, for tailor.solve and tailor.layer. Needs what tailor.dress needs.",
        params=(
            Param("name", "str", "这件衣服存成什么名字", required=True),
            Param(
                "pattern", "str", "tailor 的版型 JSON，或项目里 .json 文件的路径；要带 size", required=True
            ),
            Param("body", "str", "穿在哪个网格上；没有头的，先用一颗替身头量体", required=True),
            Param(
                "detail", "float", "网格间距乘多少：1.3 试穿，0.5 左右出成品", default=1.3, min=0.25, max=3.0
            ),
            Param("strengthen", "float", "布先硬几倍，和 tailor.dress 一样", default=2.0, min=1.0, max=20.0),
        ),
        run=_wear,
    )
)
