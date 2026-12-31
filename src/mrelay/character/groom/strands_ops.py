# SPDX-License-Identifier: GPL-3.0-only
"""`groom.strands`: locks of hair written down by the reader of the drawing, made into meshes and held against its lines."""

from __future__ import annotations

import bpy
import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from ...vision import closer
from ..trim_ops import _Place
from . import picked, strands
from .whole import _Pictures, _plan

NEEDS = 5  # numbers a control point has at least


def _read(plan, middle):
    """The locks of a plan; twins become two."""
    out = []
    for name, told in plan["locks"].items():
        points = np.asarray(told.get("points") or [], float)
        if points.ndim != 2 or len(points) < 2 or not NEEDS <= points.shape[1] <= 7:
            raise ValueError(
                f"{name}：points 至少两个点，每点 [正面列, 侧面列, 行, 半宽, 半厚, 朝向, 仰角]，后两个可省"
            )
        points[:, 0] -= middle
        lock = {
            "name": name,
            "points": points,
            "across": bool(told.get("across")),
            "colour": told.get("colour"),
        }
        lock["ridge"] = float(told.get("ridge", 0))
        out.append(lock | {"side": 1})
        if told.get("mirror"):
            out.append(lock | {"side": -1, "name": name + ".对称"})
    return out


def _views(at, plan):
    """The drawn lines in front and from her left, and where hair is."""
    pictures = _Pictures(at.pictures.seen, plan) if plan.get("hair") else at.pictures
    front, side = pictures.eye("front"), pictures.eye("right")
    if abs(front.px / side.px - 1) > 0.02:
        raise ValueError("正面和侧面要一样大：把两张图缩放成同样的头高再标定")
    lines, where = {}, {}
    for v, name, eye, middle in (
        (strands.FRONT, "front", front, front.x),
        (strands.SIDE, "right", side, 0.0),
    ):
        rgb = pictures.sheet(name)
        lines[v] = strands.Lines(closer.strokes(rgb), middle, row=side.y - front.y if v else 0.0)
        if plan.get("hair"):
            mask = picked.coloured(rgb, pictures.hair, pictures.other)
            mask = ~picked.grown(~picked.grown(mask, 3), 6)
            half = np.arange(rgb.shape[1])
            mask &= np.abs(half - eye.x) < eye.px * 1.1  # the other view may be on the same sheet
            for ring in (plan.get("marks") or {}).get(name, []):
                mask &= ~picked.inside(np.asarray(ring, float), mask.shape)
            where[v] = mask
    return front, side, lines, where


def _strands(context, values):
    plan = _plan(values.get("plan"), "locks")
    at = _Place(context)
    front, side, lines, where = _views(at, plan)
    locks = _read(plan, front.x)
    if values["fit"]:
        for lock, points in zip(locks, strands.fitted(locks, lines), strict=True):
            lock["points"] = points
    group = str(plan.get("name") or "发")
    for old in [o for o in bpy.data.objects if o.name.startswith(f"Hair.{group}.")]:
        bpy.data.objects.remove(old)
    count = 0
    for lock in locks:
        title = f"Hair.{group}.{lock['name']}"
        r = strands.rings(lock["points"], lock["across"], ridge=lock["ridge"]) * [lock["side"], 1, 1]
        points, faces, uv = strands.tube(r if lock["side"] > 0 else r[:, ::-1])
        x, z = front.place(points[:, [0, 2]] + [front.x, 0])
        y, _ = side.place(points[:, [1, 2]])
        mesh = bpy.data.meshes.new(title)
        mesh.from_pydata(at.world(np.stack([x, y, z], -1)).tolist(), [], faces)
        loops = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        mesh.uv_layers.new(name="Lock").uv.foreach_set("vector", uv[loops].astype(np.float32).ravel())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        paint = bpy.data.materials.get(title) or bpy.data.materials.new(title)
        paint.diffuse_color = (*(lock["colour"] or plan.get("colour") or (0.5, 0.5, 0.5)), 1)
        mesh.materials.append(paint)
        context.scene.collection.objects.link(bpy.data.objects.new(title, mesh))
        count += len(faces)
    said = {"locks": len(locks), "faces": count}
    held = strands.gauge(locks, lines)
    said["off_px"] = round(sum(a * b * n for a, b, n in held) / max(sum(a * n for a, _, n in held), 1e-9), 2)
    said["astray"] = {
        k["name"]: round(a, 2) for k, (a, _, n) in zip(locks, held, strict=True) if n >= 12 and a < 0.5
    }
    if where:
        names = {strands.FRONT: "front", strands.SIDE: "right"}
        said["unread"] = [
            {"view": names[v], "long": round(far), "line": told}
            for v, far, told in strands.unread(locks, lines, where)
        ][: int(values["most"])]
    text = f"做出 {len(locks)} 束，{count} 面；看得见的边离画线平均 {said['off_px']} 像素"
    if said["astray"]:
        text += f"；{len(said['astray'])} 束大半条边找不到画线，多半读错了"
    if said.get("unread"):
        text += f"；画里还有 {len(said['unread'])} 条线没有头发对应，看 unread"
    return Result(True, text, said)


REGISTRY.add(
    Operation(
        id="groom.strands",
        label="按读出来的发束做头发",
        description="Make hair from locks you read off the drawing yourself: every lock a line of control points with its place "
        "in the front and the side view, width, thickness and the way it faces. Then it is held against the drawn lines: "
        "`unread` lists drawn lines no lock has an edge on (a lock is missing, or one was made of several), `astray` the "
        "locks whose edges are drawn nowhere. Correct the plan from these and run it again. Needs groom.views.",
        params=(
            Param(
                "plan",
                "str",
                'JSON 或 JSON 文件：{"name": 组名, "colour": [r, g, b], "locks": {名字: {"points": [[正面列, 侧面列, 行, 半宽, '
                '半厚, 朝向, 仰角], ...] 从根到尖, "mirror": 另一边也做, "across": 朝向说的是宽的方向（跨过头顶的发束用）, '
                '"ridge": 0 到 1 的浅沟}}, "hair": {"front": [[x, y], ...], "right": [...]} 头发上取色的点, "other": 不是头发的'
                '点, "marks": {"front": [[[x, y], ...]]} 颜色像头发但不是头发的范围}。都是图上的像素，朝向 0 是正前方，90 是她的左边',
            ),
            Param(
                "fit",
                "bool",
                "做完再整束平移、弯曲，贴到画线上；只磨最后一两个像素，读错的救不回来",
                default=False,
            ),
            Param("most", "int", "没对上的画线最多报几条", default=20, min=0, max=200),
        ),
        run=_strands,
        effect="undoable",
    )
)
