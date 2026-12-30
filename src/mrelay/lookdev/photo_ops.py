# SPDX-License-Identifier: GPL-3.0-only
"""Operations: the photography of an animated film, and painted pictures that shimmer."""

from __future__ import annotations

import json

from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import photo, toon, toon_nodes, toon_ops

MARK, KEPT = "mrelay_shimmer", "mrelay_shimmer_links"


def _names(text):
    return [n.strip() for n in text.replace("，", ",").split(",") if n.strip()]


def _far_off(ctx, name):
    """How far a thing lies from the camera, along its axis."""
    obj = ctx.scene.objects.get(name)
    if obj is None:
        raise ValueError(f"场景里没有物体 {name}")
    camera = ctx.scene.camera
    middle = sum((Vector(c) for c in obj.bound_box), Vector()) / 8 if obj.type == "MESH" else Vector()
    shapes = ctx.evaluated_depsgraph_get()
    there = obj.evaluated_get(shapes).matrix_world @ middle
    away = -(camera.evaluated_get(shapes).matrix_world.inverted() @ there).z
    if away <= 0:
        raise ValueError(f"{name} 在镜头后面，对不上焦")
    return away


def _color(text):
    return toon_nodes.scene_color(toon.linear(text))


def _shoot(ctx, v):
    scene = ctx.scene
    if v["remove"]:
        return Result(True, "已去掉动画摄影" if photo.remove(scene) else "没有动画摄影可去掉")
    how = dict.fromkeys((*(key for key, *_ in photo.KEYED), *photo.FILM), 0.0)
    how |= photo.COLORS | photo.PRESETS[v["preset"]]
    how |= {k: x for k, x in v.items() if k not in how or (x if k in photo.COLORS else x >= 0)}
    given = [key for key, *_ in photo.KEYED] + [*photo.FILM, "fade_in", "fade_out"]
    if not any(how[key] > 0 for key in given):
        raise ValueError("还没选效果：给 preset，或把某一项的强度写成大于 0")
    if photo.needs_depth(how) and scene.camera is None:
        raise ValueError("场景里要先有相机")
    how["near"] = how["far"] = None
    if how["defocus"] > 0:
        if not v["focus"].strip():
            raise ValueError("虚化要写 focus：对焦在哪个物体上")
        how["near"] = _far_off(ctx, v["focus"].strip())
        how["far"] = _far_off(ctx, v["focus_to"].strip()) if v["focus_to"].strip() else None
    first, last = scene.frame_start, scene.frame_end
    if how["fade_in"] + how["fade_out"] > last - first:
        raise ValueError(f"淡入加淡出要短于这个镜头（{first} 到 {last} 帧）")
    how["frames"] = (first, last)
    for key in (*photo.COLORS, "fade_color"):
        how[key] = _color(how[key])
    node = photo.lay(scene, how)
    dials = [s.name for s in node.inputs if s.type == "VALUE"]
    return Result(
        True, f"动画摄影已接在最后；能打关键帧的有：{'、'.join(dials)}", {"node": node.name, "dials": dials}
    )


def settle(mat):
    """The pictures of a material lie still again."""
    if mat is None or KEPT not in mat:
        return False
    tree = mat.node_tree
    for name, source, index in json.loads(mat[KEPT]):
        node = tree.nodes.get(name)
        if node is None or not node.inputs["Vector"].is_linked:
            continue
        link = node.inputs["Vector"].links[0]
        if not link.from_node.get(MARK):
            continue  # somebody has put something else there since
        tree.links.remove(link)
        if before := tree.nodes.get(source):
            tree.links.new(before.outputs[index], node.inputs["Vector"])
    for node in [n for n in tree.nodes if n.get(MARK)]:
        tree.nodes.remove(node)
    del mat[KEPT]
    return True


def _waver(mat, v):
    """Lays every picture of the material under moving water.

    The time comes from the Scene Time node: a driver on the frame has the whole material worked out anew in
    every frame, which several faces on the screen make slow (found by kensyouen_Y).
    """
    tree, kept = mat.node_tree, []
    pictures = [n for n in tree.nodes if n.type == "TEX_IMAGE" and (not v["images"] or n.image)]
    if wanted := _names(v["images"]):
        pictures = [n for n in pictures if n.image.name in wanted or n.name in wanted]
    if not pictures:
        return 0
    t = toon_nodes._Tree(tree)
    before = set(tree.nodes)
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    held = t.math("MULTIPLY", t.math("FLOOR", t.math("DIVIDE", frame, float(v["hold"]))), float(v["hold"]))
    own = t.math("MULTIPLY", t.node("ShaderNodeObjectInfo").outputs["Random"], 50.0)  # no two in step
    clock = t.math("ADD", t.math("MULTIPLY", held, v["speed"] / 24.0), own)
    plain = t.node("ShaderNodeTexCoord").outputs["UV"]
    for node in pictures:
        link = node.inputs["Vector"].links[0] if node.inputs["Vector"].is_linked else None
        source = link.from_socket if link else plain
        spot = (link.from_node.name, list(link.from_node.outputs).index(source)) if link else ("", 0)
        kept.append((node.name, *spot))
        values = {"Vector": source, "W": clock, "Scale": v["ripples"], "Detail": 0.0}
        noise = t.node("ShaderNodeTexNoise", values, noise_dimensions="4D").outputs["Color"]
        by = t.vec("MULTIPLY", t.vec("SUBTRACT", noise, (0.5, 0.5, 0.5)), (2.0, 2.0, 0.0))
        t.put(node.inputs["Vector"], t.vec("ADD", source, t.vec("SCALE", by, v["amount"])))
    for node in set(tree.nodes) - before:
        node[MARK] = True
    mat[KEPT] = json.dumps(kept, ensure_ascii=False)
    return len(pictures)


def _shimmer(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    mats = {m for o in objects for m in toon_ops._materials(o) if m and m.node_tree}
    done = [m.name for m in mats if settle(m)]
    if v["remove"]:
        return Result(True, f"{len(done)} 个材质停下来了", {"materials": sorted(done)})
    found = {m.name: n for m in mats if (n := _waver(m, v))}
    if not found:
        raise ValueError("这些物体的材质里没有要晃的贴图；高光、花纹要画在贴图上才晃得动")
    return Result(True, f"{sum(found.values())} 张贴图会晃动", {"materials": sorted(found)})


def _dial(name, text, high):
    return Param(name, "float", f"{text}；-1 为跟着 preset", default=-1.0, min=-1.0, max=high)


def _tint(name, text):
    return Param(name, "str", f"{text}，#RRGGBB；空着为跟着 preset", default="")


for _op in (
    Operation(
        id="lookdev.photography",
        label="动画摄影",
        description="画面画好以后的摄影处理，接在合成器最后，什么材质、线条、画纸都能接：打光渐变（パラ）、"
        "柔光滤镜、透过光、十字星芒、波浪玻璃、虚化和移焦、画面震动、明灭、色散、胶片、淡入淡出。"
        "先选 preset 再单独改；每样写 0 就没有。尺寸按 480 高的画面算。强度都能在合成器的节点上打关键帧",
        params=(
            Param("preset", "enum", "先套一套现成的", default="无", choices=tuple(photo.PRESETS)),
            _dial("tint", "整体压色：整个画面罩一层颜色，灯还是亮的；夜景、水下用", 1.0),
            _tint("tint_color", "压上去的颜色"),
            _dial("para_light", "亮渐变：光从一边漫进来", 1.0),
            _tint("light_color", "亮渐变的颜色"),
            _dial("para_dark", "暗渐变：另一边压下去", 1.0),
            _tint("dark_color", "暗渐变的颜色"),
            Param(
                "para_angle", "float", "光从哪边来，度；0 为右，90 为上", default=50.0, min=-360.0, max=360.0
            ),
            Param("para_reach", "float", "渐变伸进画面多深", default=0.75, min=0.05, max=1.0),
            _dial("diffusion", "柔光滤镜：亮的地方蒙一层柔的", 1.0),
            Param("diffusion_size", "float", "柔光的范围，像素", default=14.0, min=0.5, max=200.0),
            _dial("glow", "透过光：很亮的东西烧开、晕远", 4.0),
            _dial("cross", "十字星芒", 1.0),
            Param("glow_from", "float", "多亮才算光源，1 为白纸", default=1.0, min=0.0, max=20.0),
            _dial("wave", "波浪玻璃：画面起波纹，像素", 100.0),
            Param("wave_size", "float", "一个波有多大，像素", default=36.0, min=2.0, max=1000.0),
            Param("wave_speed", "float", "波动得多快", default=1.0, min=0.0, max=20.0),
            Param("wave_hold", "int", "波几帧换一次", default=1, min=1, max=100),
            Param(
                "wave_from",
                "float",
                "离镜头这么远以外才起波，米；0 为整个画面",
                default=0.0,
                min=0.0,
                max=1e6,
            ),
            _dial("defocus", "虚化：最虚的地方多虚，像素", 60.0),
            Param("focus", "str", "对焦在哪个物体上", default=""),
            Param("focus_to", "str", "焦点移到哪个物体上；空着为不移", default=""),
            Param("focus_start", "int", "从这一帧开始移焦", default=1, min=-100000, max=100000),
            Param("focus_end", "int", "到这一帧移完", default=24, min=-100000, max=100000),
            _dial("shake", "画面震动，像素；画面会放大一点，免得露边", 100.0),
            Param("shake_way", "enum", "往哪边震", default="上下左右", choices=("上下左右", "上下", "左右")),
            Param(
                "shake_start",
                "int",
                "从这一帧开始震，shake_frames 大于 0 时有用",
                default=1,
                min=-100000,
                max=100000,
            ),
            Param("shake_frames", "int", "多少帧以后停下；0 为一直震", default=0, min=0, max=100000),
            Param("shake_hold", "int", "震动和明灭几帧换一次", default=1, min=1, max=100),
            _dial("flicker", "明灭：灯不稳", 1.0),
            _dial("split", "色散：越靠边红蓝分得越开，像素", 30.0),
            _dial("halation", "胶片：亮处的红晕", 2.0),
            _dial("soft", "胶片：翻印的柔化，像素", 20.0),
            _dial("print", "胶片：显色", 1.0),
            _dial("grain", "胶片：颗粒", 1.0),
            _dial("dust", "胶片：灰尘", 10.0),
            _dial("weave", "胶片：片门微晃，像素", 20.0),
            Param("fade_in", "int", "开头用多少帧淡入", default=0, min=0, max=100000),
            Param("fade_out", "int", "结尾用多少帧淡出", default=0, min=0, max=100000),
            Param("fade_color", "str", "从什么颜色淡入、淡到什么颜色，#RRGGBB", default="#000000"),
            Param("remove", "bool", "去掉动画摄影", default=False),
        ),
        run=_shoot,
    ),
    Operation(
        id="lookdev.shimmer",
        label="水光晃动",
        description="让材质里的贴图像隔着水一样微微晃动：眼睛里的高光、水面、宝石。任何用贴图的材质都行。"
        "时间取自场景时间节点，不用驱动，画面里东西多也不拖慢",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为选中的", default=""),
            Param("images", "str", "只晃这些贴图，写图名或节点名，逗号分隔；空着为全部", default=""),
            Param("amount", "float", "晃多远，占贴图宽的比例", default=0.02, min=0.0, max=1.0),
            Param("ripples", "float", "一张贴图里有几个波", default=4.0, min=0.1, max=200.0),
            Param("speed", "float", "晃得多快", default=1.5, min=0.0, max=50.0),
            Param("hold", "int", "几帧换一次，和一拍几一样", default=1, min=1, max=100),
            Param("remove", "bool", "停下来，材质恢复原样", default=False),
        ),
        run=_shimmer,
    ),
):
    REGISTRY.add(_op)
