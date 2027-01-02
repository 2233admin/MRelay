# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Mend a finished part on its big planes, with the edits kept in a file as on a cutting table."""

from __future__ import annotations

import itertools
import json

import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from . import layers

KEY = "时间线 "  # the shape keys made here; the basis stays the part as it came


def _mesh(context, name):
    obj = context.scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"场景里没有叫“{name}”的网格")
    keys = obj.data.shape_keys
    if keys and any(not k.name.startswith(KEY) for k in keys.key_blocks[1:]):
        raise ValueError(f"“{name}”已经有别的形态键，先处理掉再修形")
    n = len(obj.data.vertices)
    flat = np.empty(n * 3, "f")
    (keys.key_blocks[0].data if keys else obj.data.vertices).foreach_get("co", flat)
    world = np.array(obj.matrix_world)
    points = flat.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    return obj, points, [tuple(f.vertices) for f in obj.data.polygons]


def _keep(obj, ticks, edits):
    """Every edit as a shape key of its own on top of the ones before it: sliding them in turn plays the work."""
    if obj.data.shape_keys:
        for key in reversed(obj.data.shape_keys.key_blocks[1:]):
            obj.shape_key_remove(key)
    else:
        obj.shape_key_add(name="原样", from_mix=False)
    back = np.linalg.inv(np.array(obj.matrix_world)[:3, :3]).T
    base = np.empty(len(ticks[0]) * 3, "f")
    obj.data.shape_keys.key_blocks[0].data.foreach_get("co", base)
    for n, (edit, before, after) in enumerate(zip(edits, ticks[:-1], ticks[1:], strict=True), 1):
        key = obj.shape_key_add(name=f"{KEY}{n} {edit.get('why', '')}"[:60], from_mix=False)
        key.data.foreach_set("co", (base + ((after - before) @ back).ravel()).astype("f"))
        key.value = 1
    obj.data.update()


def _timeline(context, p):
    obj, points, faces = _mesh(context, p["part"])
    known = layers.handles(points, faces)
    if not p["path"]:
        edits, ticks = [], [points]
    else:
        whole = json.loads(prefs.project_file(p["path"]).read_text(encoding="utf-8"))
        edits = [e for e in whole if e.get("part", obj.name) == obj.name]
        ticks = layers.play(points, faces, edits, known)
        _keep(obj, ticks, edits)
    did = [layers.harm(a, b, faces) for a, b in itertools.pairwise(ticks)]
    out = {"layers": [len(k) for k in known], "edits": did}
    said = f"{obj.name}：从大到小 {len(known)} 层，抓手各 " + "、".join(str(len(k)) for k in known) + " 个。"
    for n, (edit, harm) in enumerate(zip(edits, did, strict=True), 1):
        said += (
            f"第 {n} 条{'（停用）' if edit.get('off') else ''} {edit.get('why', '')}：最远挪 {harm['farthest'] * 1000:.1f} 毫米，"
            f"翻面 {harm['folded']}，拉坏的边 {harm['pulled']}。"
        )
    if p["layer"] >= 0:
        if p["layer"] >= len(known):
            raise ValueError(f"只有 0 到 {len(known) - 1} 层")
        out["handles"] = layers.told(ticks[-1], known, p["layer"], p["turn"] if p["turn"] >= 0 else None)
        axes = "右 上 近" if p["turn"] >= 0 else "x y z"
        said += f"第 {p['layer']} 层的抓手（毫米，{axes}）：" + "；".join(out["handles"])
    return Result(True, said, out)


REGISTRY.add(
    Operation(
        id="asset.timeline",
        label="分层修形",
        description="Mends a finished part without building it again. Takes its mesh apart into layers, big planes first, "
        "and lists the numbered handles of one; plays a file of edits on them, where each says the layer, how far which "
        "handles go and why. Fine detail and painted colours follow. To correct an earlier edit change its numbers or "
        "switch it off in the file and play again: those after it are done again. Put the big planes right before the fine ones.",
        params=(
            Param("part", "str", "零件（对象名）", required=True),
            Param(
                "layer",
                "int",
                "列出哪一层的抓手，0 是最大的面；-1 不列",
                default=-1,
                min=-1,
                max=layers.DEPTH,
            ),
            Param(
                "turn",
                "float",
                "按从哪边看来报数：0 正面，90 角色左侧；-1 按世界坐标",
                default=-1.0,
                min=-1,
                max=360,
            ),
            Param(
                "path",
                "str",
                '项目里的时间线 JSON：[{"part": 零件, "layer": 0, "turn": 0, "move": {"抓手号": [右, 上, 近]}, "why": 为什么, '
                '"off": true 停用}]，单位米，不写 turn 就是世界坐标。不写路径就只读不改',
                default="",
            ),
        ),
        run=_timeline,
    )
)
