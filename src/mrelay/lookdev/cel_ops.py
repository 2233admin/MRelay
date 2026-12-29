# SPDX-License-Identifier: GPL-3.0-only
"""Operations of cel animation: paint, camera stand, layers, timing, and lines a hand can go over."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

import bpy
from mathutils import Color

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import (
    cel_colors,
    cel_nodes,
    cel_stand,
    cel_surface,
    cel_time,
    pencil,
    pencil_hand,
    pencil_ops,
    pencil_zones,
    toon_nodes,
    toon_ops,
)

SETTINGS = "mrelay_cel_stand"
# What a program that opens the file sees: letters every one of them can read.
FILE_NAMES = dict(
    zip(
        cel_stand.LAYERS,
        ("BG", "DROP", "BASE", "SHADE1", "SHADE2", "HILITE", "TRACE", "LINE", "GLOW"),
        strict=True,
    )
)


def _names(text):
    return [n.strip() for n in text.replace("，", ",").split(",") if n.strip()]


def _screen(color):
    """A colour of the scene as linear Rec.709."""
    return tuple(Color(color[:3]).from_scene_linear_to_rec709_linear())


def _source(mat):
    """The material that was there before the paint."""
    return mat.get(cel_nodes.SOURCE) if cel_nodes.cel_node(mat) else mat


def _painted_material(source, v, chosen, reach):
    """A cel material whose base colour comes from where the source takes it."""
    name = source.name if source else "赛璐璐"
    mat = source.copy() if source else bpy.data.materials.new(name)
    mat.name = f"赛璐璐·{name}"
    if source:
        mat[cel_nodes.SOURCE] = source
    tree = mat.node_tree
    old = toon_ops.npr_node(mat) or pencil_zones.zone_node(mat)
    old = old or next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    node = tree.nodes.new("ShaderNodeGroup")
    node.name = node.label = cel_nodes.NODE
    node.node_tree = cel_nodes.core()
    t = toon_nodes._Tree(tree)
    base = old.inputs["Base Color"] if old else None
    if old is not None:
        toon_ops._carry(tree, old.inputs["Alpha"], node.inputs["Alpha"])
    if base is not None and base.is_linked and "base" not in chosen:
        painting, gain = base.links[0].from_socket, cel_colors.gains(v["hour"], v["look"])
        for key in ("base", *cel_colors.TONES):
            socket = node.inputs[key.capitalize()]
            if key in chosen:
                socket.default_value = chosen[key]
            elif key == "light":
                t.put(socket, t.mix(0.72, painting, (1.0, 1.0, 1.0, 1.0)))
            else:
                t.put(socket, t.mix(1.0, painting, (*gain[key], 1.0), "MULTIPLY"))
    else:
        color = chosen.get("base") or (base.default_value if base is not None else (0.8, 0.8, 0.8, 1.0))
        rule = cel_colors.tones(_screen(color), v["hour"], v["look"])
        for key, value in rule.items():
            own = key in chosen and key != "base"  # a chosen base is still seen in the light of the hour
            node.inputs[key.capitalize()].default_value = (
                chosen[key] if own else toon_nodes.scene_color(value)
            )
    for name, value in (
        ("Shade Start", v["shade_start"]),
        ("Deep Start", v["deep_start"] if v["tones"] > 1 else 0.0),
        ("Light Size", v["highlight"]),
        ("Light Stretch", v["stretch"]),
        ("Reach", reach),
        ("Glow", v["glow"]),
        ("Trace Width", v["trace_width"]),
        ("Film", cel_colors.LOOKS[v["look"]].film if v["film"] < 0 else v["film"]),
    ):
        node.inputs[name].default_value = value
    tree.links.new(node.outputs[0], toon_ops._output(tree).inputs["Surface"])
    return mat


def _paint(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    if v["remove"]:
        return _strip(ctx, objects)
    toon_ops.check_slots(objects)
    chosen = {k: toon_ops._hex(v[k]) for k in ("base", *cel_colors.TONES) if v[k].strip()}
    only = set(_names(v["materials"]))
    seen = {s.name for o in objects for m in toon_ops._materials(o) if (s := _source(m)) is not None}
    if only - seen:
        lacking, there = "、".join(sorted(only - seen)), "、".join(sorted(seen))
        raise ValueError(f"这些物体上没有材质 {lacking}；现有：{there or '无'}")
    toon_ops._ensure_light(ctx)
    ctx.scene.view_settings.view_transform = "Standard"  # another curve would change every chosen colour
    made, gone = {}, {}
    for obj in objects:
        # A pipe is as large as it is thick, however long; a floor has no forms that a ray should leave out.
        thin, middle, _ = sorted(obj.dimensions)
        size = v["simplify"] * middle / max(max(map(abs, obj.matrix_world.to_scale())), 1e-9)
        reach = v["simplify"] * thin * 0.3
        if obj.type == "MESH":
            cel_nodes.set_form(obj, size)
        if not obj.material_slots:
            obj.data.materials.append(None)
        for index, current in enumerate(toon_ops._materials(obj)):
            source = _source(current)
            if only and (source is None or source.name not in only):
                continue
            key = (source, round(reach, 4))
            if key not in made:
                made[key] = _painted_material(source, v, chosen, reach)
                if source is not current:
                    cel_surface.carry(current, made[key])
            if current is not None and source is not None and source is not current:
                gone[current.name] = source.name
            toon_ops._show(obj, index, made[key])
    _relay(ctx.scene)
    cel_nodes.view(ctx.scene, cel_stand.node_of(ctx.scene) is not None)
    pencil_ops.refresh(ctx, gone)
    return Result(
        True,
        f"{len(objects)} 个物体上了赛璐璐色，{len(made)} 个材质",
        {"materials": [m.name for m in made.values()]},
    )


def _strip(ctx, objects):
    count, gone = 0, {}
    for obj in objects:
        cel_nodes.set_form(obj, None)
        for index, mat in enumerate(toon_ops._materials(obj)):
            if cel_nodes.cel_node(mat):
                source = mat.get(cel_nodes.SOURCE)
                if source:
                    gone[mat.name] = source.name
                toon_ops._put_back(obj, index, source)
                count += 1
    pencil_ops.refresh(ctx, gone)
    return Result(True, f"已还原 {count} 个材质槽", {"slots": count})


def _relay(scene):
    """The stand as it was set, wired again: the passes it reads may have changed."""
    node = cel_stand.node_of(scene)
    if node is not None:
        cel_stand.lay(scene, json.loads(node[SETTINGS]))


def _cels(scene):
    return [o for o in scene.objects if any(map(cel_nodes.cel_node, toon_ops._materials(o)))]


def _stand(ctx, v):
    scene = ctx.scene
    if v["remove"]:
        found = cel_stand.remove(scene)
        if _cels(scene):
            cel_nodes.view(scene, False)
        return Result(True, "已撤掉摄影台" if found else "场景里没有摄影台")
    if _cels(scene):
        if scene.render.engine != "BLENDER_EEVEE":
            raise ValueError("赛璐璐材质只支持 EEVEE，请先把渲染引擎换成 EEVEE")
        cel_nodes.view(scene, True)
    names = cel_stand.lay(scene, v)
    cel_stand.node_of(scene)[SETTINGS] = json.dumps(v, ensure_ascii=False)
    return Result(True, f"摄影台已架好，{len(names)} 层", {"layers": names})


def _file_node(tree, node, folder, names, single):
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.directory = str(folder)
    if single:
        out.format.media_type, out.format.file_format = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER"
    else:
        out.format.media_type, out.format.file_format = "IMAGE", "OPEN_EXR"
    out.format.color_depth = "16"
    for name in names:
        out.file_output_items.new("RGBA", FILE_NAMES[name])
        tree.links.new(node.outputs[name], out.inputs[FILE_NAMES[name]])
    return out


def _layers(ctx, v):
    scene = ctx.scene
    if scene.camera is None:
        raise ValueError("场景里要先有相机")
    node = cel_stand.node_of(scene)
    if node is None:
        raise ValueError("请先运行 lookdev.cel_stand，分层就是它叠起来的那些层")
    if v["end"] and v["end"] < v["start"]:
        raise ValueError(f"end（{v['end']}）不能小于 start（{v['start']}）")
    frames = range(v["start"], v["end"] + 1) if v["end"] else [scene.frame_current]
    root = prefs.project_root()
    folder = inside(root / "lookdev" / f"layers-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}", root)
    folder.mkdir(parents=True, exist_ok=True)
    tree, settings, before = scene.compositing_node_group, json.loads(node[SETTINGS]), scene.frame_current
    path, form = scene.render.filepath, scene.render.image_settings
    kept = {k: getattr(form, k) for k in ("media_type", "file_format", "color_mode")}
    out = None
    try:
        names = cel_stand.lay(scene, settings, apart=True)
        out = _file_node(tree, node, folder, names, v["format"] == "一个 EXR")
        form.media_type, form.file_format, form.color_mode = "IMAGE", "PNG", "RGB"
        for frame in frames:
            scene.frame_set(frame)
            out.file_name = f"layers_{frame:04d}" + ("" if v["format"] == "一个 EXR" else "_")
            scene.render.filepath = str(folder / f"picture_{frame:04d}.png")
            bpy.ops.render.render(write_still=True, scene=scene.name)
        if v["clean"]:  # the background once more with nothing before it, to move the cels over
            _clean_ground(scene, folder, frames)
    finally:
        if out is not None:
            tree.nodes.remove(out)
        cel_stand.lay(scene, settings)
        for key, value in kept.items():
            setattr(form, key, value)
        scene.render.filepath = path
        scene.frame_set(before)
    files = sorted(f.name for f in folder.iterdir())
    return Result(
        True,
        f"{len(frames)} 帧，每帧 {len(names)} 层",
        {"folder": str(folder), "layers": [FILE_NAMES[n] for n in names], "files": files},
    )


def _clean_ground(scene, folder, frames):
    hidden = [(o, "visible_camera", o.visible_camera) for o in _cels(scene)]
    hidden += [(o, "hide_render", o.hide_render) for o in pencil.objects_of(scene)]
    tree, form = scene.compositing_node_group, scene.render.image_settings
    try:
        for obj, key, _ in hidden:
            setattr(obj, key, key == "hide_render")
        scene.compositing_node_group = None
        form.file_format = "OPEN_EXR"
        for frame in frames:
            scene.frame_set(frame)
            scene.render.filepath = str(folder / f"background_{frame:04d}.exr")
            bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        scene.compositing_node_group = tree
        for obj, key, value in hidden:
            setattr(obj, key, value)


def _timing(ctx, v):
    scene = ctx.scene
    if v["objects"].strip():
        objects = toon_ops._targets(ctx, v["objects"], (*toon_ops.SHAPES, "ARMATURE", "EMPTY", "CURVES"))
    else:
        objects = [o for o in scene.objects if o.type not in {"CAMERA", "LIGHT"}]
    whole = list(dict.fromkeys(one for o in objects for one in cel_time.everything(o)))
    count = 0
    for obj in whole:
        for curve in cel_time.curves(obj):
            cel_time.hold(curve, v["step"], scene.frame_start)
            count += 1
    if v["step"] > 1 and not count:
        raise ValueError("这些物体没有动画曲线")
    scene.frame_set(scene.frame_current)
    said = {1: "每帧都动"}.get(v["step"], f"一拍{'零一二三四五六七八'[v['step']]}")
    return Result(True, f"{said}：{count} 条曲线", {"curves": count, "objects": [o.name for o in whole]})


def _hand(ctx, v):
    scene = ctx.scene
    if scene.camera is None:
        raise ValueError("场景里要先有相机")
    wanted, known = _names(v["sets"]), pencil.owned(scene)
    if not known:
        raise ValueError("还没有线集，请先运行 lookdev.pencil_lines")
    if missing := set(wanted) - set(known):
        raise ValueError(f"没有这个线集：{'、'.join(sorted(missing))}；现有：{'、'.join(known)}")
    if v["end"] and v["end"] < v["start"]:
        raise ValueError(f"end（{v['end']}）不能小于 start（{v['start']}）")
    frames = range(v["start"], v["end"] + 1, v["step"]) if v["end"] else [scene.frame_current]
    made, strokes = [], 0
    for name in wanted or known:
        for source in pencil.objects_of(scene, name):
            obj, count = pencil_hand.bake(scene, source, frames, v["slack"])
            source.hide_render = source.hide_viewport = True
            made.append(obj.name)
            strokes += count
    return Result(
        True, f"{len(frames)} 张画，{strokes} 笔，可以动手改了", {"objects": made, "strokes": strokes}
    )


def _amount(name, text, default, top=10.0):
    return Param(name, "float", text, default=default, min=0.0, max=top)


def _color(name, text):
    return Param(name, "str", f"{text}，#RRGGBB；空着按底色配", default="")


_FRAMES = (
    Param("start", "int", "第一帧", default=1, min=0, max=1000000),
    Param("end", "int", "最后一帧；0 为只做当前帧", default=0, min=0, max=1000000),
)

for _op in (
    Operation(
        id="lookdev.cel_paint",
        label="赛璐璐上色",
        description="手绘动画的平涂：底色、一号影、二号影、高光各有指定的颜色，影子概括成大块、不跟着小起伏走。"
        "颜色空着时按底色配（影子换色相，不是压暗）。旁边的灯在身上落一块自己的颜色。"
        "glow 大于 0 的是透过光：自己发光，摄影台上会晕开。要色线、影子圆整和胶片味，再用 cel_stand",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为选中的", default=""),
            Param("materials", "str", "只换这些材质，逗号分隔；空着为全部", default=""),
            _color("base", "底色"),
            _color("shade", "一号影"),
            _color("deep", "二号影"),
            _color("light", "高光"),
            _color("trace", "影子和高光边上的色线"),
            Param("hour", "enum", "自动配色按什么时候的光", default="昼", choices=tuple(cel_colors.HOURS)),
            Param(
                "look",
                "enum",
                "哪种味道：影子换多少色相、颜料的色域、胶片显色",
                default="80 年代电影",
                choices=tuple(cel_colors.LOOKS),
            ),
            Param("film", "float", "材质里的胶片显色；-1 为跟着 look", default=-1.0, min=-1.0, max=1.0),
            Param("trace_width", "float", "材质里色线的粗细，像素；0 为没有", default=0.8, min=0.0, max=20.0),
            Param("tones", "int", "影子有几级", default=2, min=1, max=2),
            Param("shade_start", "float", "多暗算一号影，0.5 为明暗交界", default=0.5, min=0.0, max=1.0),
            Param("deep_start", "float", "多暗算二号影", default=0.2, min=0.0, max=1.0),
            Param(
                "simplify",
                "float",
                "影子概括的程度，占物体大小的比例：比它小的起伏不出影子；0 为照原形",
                default=0.12,
                min=0.0,
                max=1.0,
            ),
            Param("highlight", "float", "高光大小；0 为没有", default=0.2, min=0.0, max=2.0),
            Param("stretch", "float", "高光拉成一圈，用在头发和管子上", default=0.0, min=0.0, max=1.0),
            Param("glow", "float", "透过光的强度；0 为不发光", default=0.0, min=0.0, max=100.0),
            Param("remove", "bool", "换回原来的材质", default=False),
        ),
        run=_paint,
    ),
    Operation(
        id="lookdev.cel_stand",
        label="摄影台",
        description="把赛璐璐一层层叠在背景上再拍成胶片：影子边缘圆整、影子和高光描色线、赛璐璐在背景上的投影、"
        "透过光、胶片红晕、颗粒、画面微晃，每样都能单独关（写 0）。尺寸按 480 高的画面算。只支持 EEVEE",
        params=(
            _amount("round", "影子边缘圆整的范围，像素；小于它的碎影会去掉", 3.0, 40.0),
            _amount("trace", "色线的粗细，像素", 0.8, 20.0),
            _amount("trace_opacity", "色线的浓淡", 1.0, 1.0),
            _amount("trace_light", "高光边上的色线，占影子边上的几成", 0.6, 1.0),
            _amount("carbon", "描线机转印的线：墨色不匀、边缘发毛", 0.5, 2.0),
            Param("hold", "int", "转印的痕迹几帧换一次，和一拍几一样", default=2, min=1, max=100),
            _amount("ground_paint", "背景画成水粉", 0.0, 3.0),
            _amount("ground_blur", "背景虚化，像素", 0.0, 100.0),
            _amount("drop", "赛璐璐落在背景上的投影有多深", 0.3, 1.0),
            _amount("drop_distance", "投影离开多远，像素", 3.0, 200.0),
            _amount("drop_blur", "投影边缘多虚，像素", 1.5, 100.0),
            _amount("glow", "透过光", 1.0),
            _amount("glow_size", "透过光晕开的大小，倍数", 1.0),
            _amount("halation", "亮处的红晕", 0.5),
            _amount("soft", "翻印的柔化，像素", 0.25),
            _amount("print", "胶片显色：负片、印片和三层染料", 1.0, 1.0),
            _amount("grain", "颗粒", 0.08, 1.0),
            _amount("dust", "灰点", 0.0),
            _amount("weave", "画面晃动，像素", 0.2, 20.0),
            Param("remove", "bool", "撤掉摄影台", default=False),
        ),
        run=_stand,
    ),
    Operation(
        id="lookdev.cel_layers",
        label="分层输出",
        description="把摄影台上的每一层单独存出来：背景、投影、底色、一号影、二号影、高光、色线、线、透过光。"
        "颜色已乘透明度，从下往上正常叠、最后一层相加，就回到加胶片味以前的画面",
        params=(
            *_FRAMES,
            Param("format", "enum", "文件", default="一个 EXR", choices=("一个 EXR", "每层一个文件")),
            Param("clean", "bool", "另存一张没有角色的完整背景", default=False),
        ),
        run=_layers,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.cel_timing",
        label="一拍二、一拍三",
        description="一张画停几帧，相机照样每帧动。连着父级和骨架一起停，关键帧不改；step 写 1 就还原",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为相机和灯以外的全部", default=""),
            Param("step", "int", "一张画停几帧", default=2, min=1, max=8),
        ),
        run=_timing,
    ),
    Operation(
        id="lookdev.pencil_hand",
        label="线条转成手能改的",
        description="把线集现在的线变成普通的蜡笔画，每张一个关键帧，点数减到方便拖动，粗细和颜色照旧。原线集隐藏起来",
        params=(
            Param("sets", "str", "线集名，逗号分隔；空着为全部", default=""),
            *_FRAMES,
            Param("step", "int", "每几帧一张", default=2, min=1, max=100),
            Param("slack", "float", "减点时允许差多少像素", default=0.3, min=0.0, max=20.0),
        ),
        run=_hand,
    ),
):
    REGISTRY.add(_op)
