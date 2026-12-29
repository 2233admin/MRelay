# SPDX-License-Identifier: GPL-3.0-only
"""One operation that puts any of the drawing tools in a material, or on an input of the toon material."""

from __future__ import annotations

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import toon_ops, toon_tools


def _tool(ctx, v):
    kind, mode, into = v["kind"], v["mode"].strip(), v["into"].strip()
    if into and not v["remove"] and kind not in toon_tools.MASKS:
        raise ValueError(f"{toon_tools.LABELS[kind]}给出的是坐标或颜色，不能当蒙版；不写 into，自己接线")
    if into and not v["objects"].strip():
        raise ValueError("写了 into 就要写 objects")
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES) if v["objects"].strip() else []
    materials = list(dict.fromkeys(m for o in objects for m in toon_ops._materials(o) if m))
    if objects and not materials:
        raise ValueError("这些物体没有材质")
    cores = {}
    if into:
        cores = {m: core for m in materials if (core := toon_ops.npr_node(m))}
        if not cores:
            raise ValueError("这些物体没有卡通材质，请先运行 lookdev.toon_apply")
        for core in cores.values():
            socket = core.inputs.get(into)
            if socket is None or socket.type not in ("RGBA", "VALUE"):
                names = "、".join(s.name for s in core.inputs if s.type in ("RGBA", "VALUE"))
                raise ValueError(f"卡通材质没有颜色或数值输入 {into}，有：{names}")
    locked = [m.name for m in cores or materials if not m.is_editable]
    if locked:
        raise ValueError(f"这些材质来自别的文件，改不了：{'、'.join(locked)}")
    if v["remove"]:
        if not into:
            raise ValueError("remove 要和 into 一起用：说清楚拿掉哪个输入上的叠加")
        for mat, core in cores.items():
            toon_tools.take_off(mat.node_tree, core, into)
        return Result(
            True, f"已拿掉 {len(cores)} 个材质里 {into} 上的叠加", {"materials": [m.name for m in cores]}
        )

    color = toon_ops._hex(v["color"])
    before = set(bpy.data.node_groups)
    group = toon_tools.tool_group(kind, mode, v["axis"], v["detail"], v["invert"], v["stops"])
    names = [i.name for i in group.interface.items_tree if i.in_out == "OUTPUT"]
    if v["output"] and v["output"] not in names:
        for new in set(bpy.data.node_groups) - before:
            bpy.data.node_groups.remove(new)
        raise ValueError(f"没有输出 {v['output']}，有：{'、'.join(names)}")
    for mat in cores or materials:
        node = toon_tools.place(mat.node_tree, group, v["coords"], v["scale"])
        if "Time" in node.inputs:
            drive = node.inputs["Time"].driver_add("default_value").driver
            drive.expression = f"frame / {ctx.scene.render.fps / ctx.scene.render.fps_base:g}"
        if into:
            mask = toon_tools.mask_of(mat.node_tree, node, kind, mode, v["output"])
            toon_tools.lay_on(mat.node_tree, cores[mat], into, mask, color, v["value"])
    where = f"，叠在 {len(cores)} 个材质的 {into} 上" if into else ""
    where = where or (
        f"，放进 {len(materials)} 个材质" if materials else "；在着色器编辑器的 添加 > 组 里使用"
    )
    return Result(
        True,
        f"已生成“{group.name}”{where}",
        {
            "group": group.name,
            "inputs": [i.name for i in group.interface.items_tree if i.in_out == "INPUT"],
            "outputs": names,
            "materials": [m.name for m in cores or materials],
        },
    )


_LIST = "；".join(f"{kind} {toon_tools.LABELS[kind]}：{' '.join(m)}" for kind, m in toon_tools.MODES.items())

REGISTRY.add(
    Operation(
        id="lookdev.toon_tool",
        label="形状、纹理、曲率",
        description="Goo Engine 那一套画图节点：距离形状和运算、坐标变换、噪声、OKLab 色带、六边形、旋涡、"
        "水波、分凹凸的曲率。不写 objects 只生成节点组；写了就放进这些物体的材质；再写 into 就当蒙版，"
        "把 color 或 value 叠到卡通材质的那个输入上，比如 kind=curvature、into=Base Color 给棱边上色",
        params=(
            Param("kind", "enum", "哪一类", default="shape", choices=tuple(toon_tools.MODES)),
            Param("mode", "str", f"哪一种，留空用第一个。{_LIST}", default=""),
            Param("objects", "str", "放进这些物体的材质，逗号分隔；留空只生成节点组", default=""),
            Param(
                "into", "str", "叠到卡通材质的哪个输入，比如 Base Color、Shade Gain、Reflection", default=""
            ),
            Param("output", "str", "用哪个输出当蒙版；曲率默认 Convex 凸边，凹缝写 Concave", default=""),
            Param("color", "str", "into 是颜色时叠什么颜色，#RRGGBB", default="#FFFFFF"),
            Param("value", "float", "into 是数值时叠什么数", default=1.0),
            Param(
                "coords",
                "enum",
                "按什么坐标画；object 从上往下投，front 从正面投",
                default="uv",
                choices=("uv", "object", "front", "generated"),
            ),
            Param("scale", "float", "坐标放大几倍", default=1.0),
            Param(
                "axis",
                "enum",
                "坐标变换绕哪个轴；六边形写 y 开头的会转成竖排",
                default="xyz",
                choices=toon_tools.AXES,
            ),
            Param("detail", "int", "噪声和 onion 叠几层", default=4, min=1, max=8),
            Param("stops", "int", "色带有几个颜色", default=3, min=2, max=8),
            Param("invert", "bool", "形状里外反过来", default=False),
            Param("remove", "bool", "拿掉 into 上的叠加", default=False),
        ),
        run=_tool,
        ask=True,
    )
)
