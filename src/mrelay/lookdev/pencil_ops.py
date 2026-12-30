# SPDX-License-Identifier: GPL-3.0-only
"""Operations on line sets: what is drawn, with which pen, and the lines on their own."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import (
    cel_nodes,
    painted,
    pencil,
    pencil_brush,
    pencil_more,
    pencil_out,
    pencil_paint,
    pencil_pen,
    pencil_stamp,
    pencil_zones,
    toon,
    toon_lines,
    toon_nodes,
    toon_ops,
    zone_material,
)

DEEP = 0.32  # a line in the colour of its surface is this much darker


def _mean(image):
    """The average colour of a picture, linear."""
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, image.channels)[::97]
    if image.channels < 3:
        pixels = pixels[:, :1].repeat(3, 1)
    if not image.is_float and image.colorspace_settings.name == "sRGB":  # bytes come as they are stored
        pixels = np.where(pixels <= 0.04045, pixels / 12.92, ((pixels + 0.055) / 1.055) ** 2.4)
        return list(toon_nodes.scene_color(pixels[:, :3].mean(0).tolist())[:3])
    return pixels[:, :3].mean(0).tolist()


def _tint(mat):
    """The colour of a line on this material: its own colour, darker and richer."""
    if mat is None or mat.node_tree is None:
        return None
    core = toon_ops.npr_node(mat) or pencil_zones.zone_node(mat) or zone_material.node_of(mat)
    node = core or next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if node is None:
        return None
    socket = node.inputs["Base Color"]
    base = list(socket.default_value)[:3]
    if socket.is_linked:
        source = socket.links[0].from_node
        image = getattr(source, "image", None)
        if image is None or (not image.has_data and not image.size[0]):
            return None
        base = _mean(image)
    top = max(*base, 1e-4)
    return (*(DEEP * c * (c / top) ** 0.8 for c in base), 1.0)


# Where a material of ours keeps the one it stands in for.
SOURCES = (toon_ops.SOURCE, pencil_zones.SOURCE, painted.SOURCE, cel_nodes.SOURCE, zone_material.SOURCE)


STALE = pencil.OWN + "_stale"  # on a line set that no longer fits the scene


def _objects(ctx, v):
    if v["objects"].strip():
        return toon_ops._targets(ctx, v["objects"])
    # Eyes and brows are drawn on already; any material but a toon one may have lines.
    drawn = set(toon_ops._all_toon(ctx.scene))
    return [
        o
        for o in ctx.scene.objects
        if o.type == "MESH" and not o.hide_render and not (o in drawn and toon_ops._is_drawn(o))
    ]


def _lines(ctx, v):
    scene = ctx.scene
    if scene.camera is None:
        raise ValueError("线按相机视角算，场景里要先有相机")
    v = v | {"name": v["name"].strip(), "rgb": toon.linear(v["color"])}
    if not v["name"]:
        raise ValueError("线集要有名字")
    if not pencil.widths_of(v["hidden_lines"]) and not any(v[key] > 0 for key, *_ in pencil.KINDS):
        raise ValueError("每种线的粗细都是 0，没有要画的线")
    if v["fold_min"] > v["fold_max"]:
        raise ValueError("fold_min 不能大于 fold_max")
    for name in _names(v["groups"]):
        if name not in bpy.data.collections:
            raise ValueError(f"没有这个集合：{name}")
    _pens(scene, v["pens"])
    _check_pen(v)
    sets = pencil.owned(scene)
    v["order"] = (
        sets[v["name"]]["order"]
        if v["name"] in sets
        else 1 + max((s["order"] for s in sets.values()), default=0)
    )
    objects = _objects(ctx, v)
    if not objects:
        raise ValueError("场景里没有可以勾线的网格")
    mats = {m for o in objects for m in toon_ops._materials(o) if m}
    everyone = mats | {m for o in scene.objects if o.type == "MESH" for m in toon_ops._materials(o) if m}
    for name in _names(v["see_through"]) + _names(v["no_intersection"]):
        if not _chosen(name, everyone):
            raise ValueError(f"场景里没有这个材质：{name}")
    for name in _names(v["materials"]):
        if not _chosen(name, mats):
            raise ValueError(f"这些物体上没有这个材质：{name}")
    sets = dict(sorted((sets | {v["name"]: v}).items(), key=lambda item: item[1]["order"]))
    _redraw(ctx, sets)
    return Result(
        True, f"线集“{v['name']}”已画好，场景里共 {len(sets)} 个线集", {"name": v["name"], "sets": list(sets)}
    )


def _filled(v, params):
    """Settings saved by an older version, with what has come since at its default."""
    return {p.name: p.default for p in params} | v


def _check_pen(v):
    for key in ("brush_map", "width_image", "color_image", *pencil_more.PICTURES):
        if v[key].strip():  # Blender would look for it where the program was started
            v[key] = str(prefs.project_root() / bpy.path.abspath(v[key].strip()))
    for key in ("pressure_curve", *pencil_more.CURVES):
        pencil_pen.curve_of(v[key])
    pencil_more.ranges(v["color_range"])
    pencil_stamp.check(v)
    if v["alpha_measure"] and v["alpha_measure"] not in bpy.data.objects:
        raise ValueError(f"没有这个物体：{v['alpha_measure']}")
    for key in ("width_image", "color_image", *pencil_more.PICTURES):
        if v[key].strip():
            toon_ops._picture(v[key])  # says so if it is not there


def _pens(scene, text):
    """{kind: pen} out of "外轮廓=粗笔, 硬边=细笔"."""
    known, labels = json.loads(scene.get(pencil.PENS, "{}")), {label: key for key, label in pencil.KINDS}
    labels |= {"隐藏" + label: f"{pencil.BEHIND}:{key}" for key, label in pencil.KINDS}
    labels["隐藏线"] = pencil.BEHIND
    known = {name: _filled(pen, _PEN) for name, pen in known.items()}
    out = {}
    for part in _names(text):
        kind, _, name = (x.strip() for x in part.partition("="))
        if labels.get(kind, kind) not in {*pencil.NUMBER, *labels.values()}:
            raise ValueError(f"没有这种线：{kind}；可用：{'、'.join(labels)}")
        if name not in known:
            raise ValueError(
                f"没有这支笔：{name}；用 lookdev.pencil_pen 做。现有：{'、'.join(known) or '无'}"
            )
        out[labels.get(kind, kind)] = known[name]
    return out


def _pen(ctx, v):
    scene, name = ctx.scene, v["name"].strip()
    if not name:
        raise ValueError("笔要有名字")
    _check_pen(v)
    if v["measure"] and v["measure"] not in bpy.data.objects:
        raise ValueError(f"没有这个物体：{v['measure']}")
    pens = json.loads(scene.get(pencil.PENS, "{}"))
    pens[name] = v | {"name": name, "rgb": toon.linear(v["color"])}
    scene[pencil.PENS] = json.dumps(pens, ensure_ascii=False)
    sets = pencil.owned(scene)
    if any(name == part.partition("=")[2].strip() for s in sets.values() for part in _names(s["pens"])):
        _redraw(ctx, sets)
    return Result(True, f"笔“{name}”已备好，在线集的 pens 里写 种类={name}", {"pens": list(pens)})


def _redraw(ctx, sets):
    scene = ctx.scene
    sets, targets = {name: _filled(s, _LINES) for name, s in sets.items()}, {}
    for name, s in sets.items():
        # An object named long ago may be gone by now; the rest of its set is still drawn.
        there = [n for n in _names(s["objects"]) if n in scene.objects]
        gone = s["objects"].strip() and not there
        targets[name] = [] if gone or not s["on"] else _objects(ctx, s | {"objects": ",".join(there)})
        if s["materials"].strip():  # none left of its materials: nothing to draw, rather than everything
            found = {m for o in targets[name] for m in toon_ops._materials(o) if m}
            targets[name] = targets[name] if _chosen(s["materials"], found) else []
    everything = {o for objects in targets.values() for o in objects}
    mats = {m for o in everything for m in toon_ops._materials(o) if m}
    walls = mats | {m for o in scene.objects if o.type == "MESH" for m in toon_ops._materials(o) if m}
    sets = {
        name: s
        | {
            "pens": _pens(scene, s["pens"]),
            "pens_text": s["pens"],
            "groups_list": [n for n in _names(s["groups"]) if n in bpy.data.collections],
        }
        for name, s in sets.items()
    }
    asked = any(p["tint"] > 0 for s in sets.values() for p in (s, *s["pens"].values()))
    tints = {m: shade for m in sorted(mats, key=lambda m: m.name) if asked and (shade := _tint(m))}
    chosen = {
        name: {
            "only": _chosen(s["materials"], mats),
            "clear": _chosen(s["see_through"], walls),
            "uncut": _chosen(s["no_intersection"], walls),
        }
        for name, s in sets.items()
    }
    pencil.rebuild(scene, sets, targets, chosen, tints)
    toon_lines.remove(scene)
    for obj in everything:
        toon_ops._strip_outline(obj)


def refresh(ctx, gone):
    """Line sets hold on to materials. To be called when objects have been given others.

    gone: {name of a material of ours that was taken off: name of the one it stood in for}. A set that asked
    for the first asks for the second from now on.
    """
    for obj in pencil.objects_of(ctx.scene):
        s = json.loads(obj[pencil.OWN])
        s["materials"] = ",".join(dict.fromkeys(gone.get(n, n) for n in _names(s["materials"])))
        obj[pencil.OWN] = json.dumps(s, ensure_ascii=False)
        if s["materials"] or s["tint"] > 0:
            obj[STALE] = True
    _catch_up(ctx)


def _catch_up(ctx):
    """Draws the sets again if materials changed under them; if their camera is gone, once there is one."""
    if pencil.camera_of(ctx.scene) and any(STALE in obj for obj in pencil.objects_of(ctx.scene)):
        _redraw(ctx, pencil.owned(ctx.scene))


def _chosen(names, mats):
    """The materials of that name; one we made also answers to the name of the one it replaced."""
    wanted = set(_names(names))
    return sorted((m for m in mats if wanted & _called(m)), key=lambda m: m.name)


def _called(mat):
    out, left = set(), [mat]
    while left:
        mat = left.pop()
        if mat.name not in out:
            out.add(mat.name)
            left += [m for key in SOURCES if isinstance(m := mat.get(key), bpy.types.Material)]
    return out


def _remove(ctx, v):
    scene, name = ctx.scene, v["name"].strip()
    sets = pencil.owned(scene)
    if name and name not in sets:
        raise ValueError(f"没有这个线集：{name}；现有：{'、'.join(sets) or '无'}")
    rest = {key: s for key, s in sets.items() if name and key != name}
    if rest and pencil.camera_of(scene):  # what the removed one had claimed goes back to the others
        _redraw(ctx, rest)
    else:
        pencil.remove(scene, name or None)
        for obj in pencil.objects_of(scene) if rest else ():
            obj[STALE] = True
    return Result(True, "已去掉线集", {"sets": list(rest)})


SHADE = "#8A7BA8"  # what a base colour is multiplied by in the darkest zone


def _zone_table(v):
    """The zones from the darkest up: where each starts, 0 to 1, and what multiplies the base colour there.

    The colours are linear Rec.709, which is what `_Tree.mix` takes.
    """
    count, cuts = v["zones"], _names(v["cuts"])
    if cuts:
        try:
            cuts = [float(c) for c in cuts]
        except ValueError:
            raise ValueError(f"cuts 要写成逗号分隔的数：{v['cuts']}") from None
        if cuts != sorted(set(cuts)) or not all(0 < c < 1 for c in cuts):
            raise ValueError("cuts 要在 0 到 1 之间，从小到大，不能重复")
        count = len(cuts) + 1
    else:
        # Half the light is where the form turns away. The first cut lies there, the rest split the shade.
        cuts = [0.5 * (k + 1) / (count - 1) for k in range(count - 1)]
    colors = _names(v["colors"])
    if colors and len(colors) != count:
        raise ValueError(f"有 {count} 级色阶，colors 要写 {count} 个颜色，从暗到亮")
    if colors:
        gains = [toon.linear(c) for c in colors]
    else:
        dark = toon.linear(v["shade"])
        shares = [k / (count - 1) for k in range(count)]
        gains = [(*(d + (1 - d) * s for d in dark[:3]), 1.0) for s in shares]
    return list(zip([0.0, *cuts], gains, strict=True))


def _zones_off(objects):
    """Gives back the materials under the zones: how many slots, {name of the zones: of what they covered}."""
    count, gone = 0, {}
    for obj in objects:
        for index, mat in enumerate(toon_ops._materials(obj)):
            if pencil_zones.zone_node(mat):
                source = mat.get(pencil_zones.SOURCE)
                if source:
                    gone[mat.name] = source.name
                toon_ops._put_back(obj, index, source)
                count += 1
    return count, gone


def _zones_on(objects, make):
    """Puts zones in every slot, `make(source)` for each material they cover. (made, gone as `_zones_off`)"""
    made, gone = {}, {}
    for obj in objects:
        if not obj.data.materials:
            obj.data.materials.append(None)
        for index, current in enumerate(toon_ops._materials(obj)):
            old = pencil_zones.zone_node(current)
            source = current.get(pencil_zones.SOURCE) if old else current
            if old and source:
                gone[current.name] = source.name
            if source not in made:
                made[source] = make(source)
            toon_ops._show(obj, index, made[source])
    return made, gone


def _zones(ctx, v):
    scene = ctx.scene
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    if v["remove"]:
        count, gone = _zones_off(objects)
        refresh(ctx, gone)
        return Result(True, f"已还原 {count} 个材质槽", {"slots": count})
    toon_ops.check_slots(objects)
    if scene.camera is None and (v["edge"] > 0 or v["stroke_size"] > 0):
        raise ValueError("笔触和边缘扰动按相机画面算，场景里要先有相机")
    style = v | {"zones": _zone_table(v), "stroke_gain": toon.linear(v["stroke_color"])}
    toon_ops._ensure_light(ctx)  # changes the scene, so only once all that was asked for makes sense
    lens, flat = 1.0, False
    if scene.camera is not None:
        shape = scene.camera.calc_matrix_camera(
            bpy.context.evaluated_depsgraph_get(),
            x=scene.render.resolution_x,
            y=scene.render.resolution_y,
        )
        lens, flat = shape[1][1], scene.camera.data.type == "ORTHO"
    scale = lens * pencil_zones.HIGH / 2
    made, gone = _zones_on(objects, lambda source: _zone_material(source, style, scale, flat))
    refresh(ctx, gone)
    return Result(
        True,
        f"{len(objects)} 个物体换成 {len(style['zones'])} 级色阶",
        {"materials": [m.name for m in made.values()]},
    )


def _zone_material(source, style, scale, flat):
    """A material that shows only zones, and takes its colour from where the source takes it."""
    name = source.name if source else "色阶"
    mat = source.copy() if source else bpy.data.materials.new(name)
    mat.name = f"色阶·{name}"
    if source:
        mat[pencil_zones.SOURCE] = source
    tree = mat.node_tree
    node = tree.nodes.new("ShaderNodeGroup")
    node.name = node.label = pencil_zones.NODE
    node.node_tree = pencil_zones.group(name, style, scale, flat)
    old = toon_ops.npr_node(mat) or next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if old is not None:
        for key in ("Base Color", "Alpha"):
            toon_ops._carry(tree, old.inputs[key], node.inputs[key])
    out = toon_ops._output(tree)
    tree.links.new(node.outputs[0], out.inputs["Surface"])
    return mat


def _names(text):
    return [n.strip() for n in text.replace("，", ",").split(",") if n.strip()]


def _render(ctx, v):
    scene = ctx.scene
    if scene.camera is None:
        raise ValueError("场景里要先有相机")
    _catch_up(ctx)
    labels = {label: key for key, label, *_ in pencil.KINDS}
    kinds = {labels.get(k, k) for k in _names(v["kinds"])}
    if unknown := kinds - set(labels.values()):
        raise ValueError(f"没有这种线：{'、'.join(sorted(unknown))}；可用：{'、'.join(labels)}")
    wanted, known = _names(v["sets"]), pencil.owned(scene)
    if missing := set(wanted) - set(known):
        raise ValueError(f"没有这个线集：{'、'.join(sorted(missing))}；现有：{'、'.join(known) or '无'}")
    picks = []
    for obj in pencil.objects_of(scene):
        own = json.loads(obj[pencil.OWN])
        if (not wanted or own["name"] in wanted) and v["number"] in (0, own["number"]):
            picks.append((obj, own))
    if not picks:
        raise ValueError("没有符合条件的线集，请先运行 lookdev.pencil_lines")
    root = prefs.project_root()
    stem = root / "lookdev" / f"lines-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    file = inside(stem.with_suffix("." + v["format"].lower()), root)
    file.parent.mkdir(parents=True, exist_ok=True)
    if v["format"] == "SVG":
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            count = pencil_out.write_svg(
                file, scene, bpy.context.evaluated_depsgraph_get(), picks, kinds, v["which"]
            )
        return Result(True, f"{count} 笔已存成矢量图 {file}", {"file": str(file), "strokes": count})
    if v["depth"] and v["depth_near"] >= v["depth_far"]:
        raise ValueError("depth_near 要小于 depth_far")
    span = (v["depth_near"], v["depth_far"]) if v["depth"] else None
    path = scene.render.filepath
    try:
        with pencil_out.alone(scene, picks, kinds, v["which"]), pencil_out.by_depth(scene, picks, span):
            scene.render.filepath = str(file)
            bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        scene.render.filepath = path
    if v["background"].strip():
        pencil_out.fill(file, toon.linear(v["background"]))
    return Result(True, f"已单独出线，存在 {file}", {"file": str(file)})


def _paint(ctx, v):
    scene = ctx.scene
    if v["style"] == "去掉":
        gone = pencil_paint.remove(scene)
        return Result(True, "已去掉画纸" if gone else "场景里没有画纸", {"removed": gone})
    style = dict(pencil_paint.STYLES[v["style"]])
    for key in style:
        style[key] *= v[key]
    pencil_paint.lay(scene, style | {key: v[key] for key in ("paper", "border", "amount")})
    return Result(True, f"整张画面按{v['style']}处理", {"style": v["style"]})


def _times(name, label):
    return Param(name, "float", label + "，1 为这种画法的默认", default=1.0, min=0.0, max=10.0)


def _px(name, label, default):
    return Param(
        name,
        "float",
        label + "，像素（按 480 高的画面算，随出图大小等比变化）；0 为不画",
        default=default,
        min=0.0,
        max=200.0,
    )


def _angle(name, label, default, low=0.0, high=3.14159):
    return Param(name, "float", label, default=default, min=low, max=high, subtype="ANGLE")


_PEN = (
    Param("color", "str", "线的颜色 #RRGGBB", default="#2A1A1E"),
    Param("tint", "float", "线色随表面颜色走的程度，1 为表面颜色的深色", default=0.0, min=0.0, max=1.0),
    Param("opacity", "float", "不透明度", default=1.0, min=0.0, max=1.0),
    Param("fixed", "bool", "粗细固定像素，不随出图大小等比变化", default=False),
    Param("pressure", "enum", "笔压曲线", default="两头尖", choices=tuple(pencil_pen.PRESSURES)),
    Param(
        "pressure_curve",
        "str",
        "自己的笔压曲线，从起笔到收笔，如 0=0.2,0.5=1,1=0；写了就代替 pressure",
        default="",
    ),
    Param("flat", "float", "扁笔头：顺着笔头方向走的线变细多少", default=0.0, min=0.0, max=1.0),
    _angle("flat_angle", "扁笔头朝哪个方向，0 为横，逆时针", 0.785, -6.3, 6.3),
    Param("taper", "float", "笔压的强度", default=0.75, min=0.0, max=1.0),
    Param("fade", "float", "两头变淡的程度", default=0.0, min=0.0, max=1.0),
    _angle("split_angle", "折过这个角度就断成两笔；0 为不断", 0.6),
    _angle("start_angle", "闭合的线从画面的哪个方向起笔，0 为右，逆时针", 2.36, -6.3, 6.3),
    Param("smooth", "int", "顺线的次数", default=12, min=0, max=200),
    Param("shortest", "float", "短于这么多像素的碎线不画", default=3.0, min=0.0, max=1000.0),
    Param("extend", "float", "线头伸出的像素", default=0.0, min=0.0, max=200.0),
    Param("extend_vary", "float", "每一笔伸出多少不一的程度", default=0.6, min=0.0, max=1.0),
    Param("shift", "float", "线往外（负数往里）挪的像素", default=0.0, min=-200.0, max=200.0),
    Param("shift_x", "float", "线往右挪的像素", default=0.0, min=-1000.0, max=1000.0),
    Param("shift_y", "float", "线往上挪的像素", default=0.0, min=-1000.0, max=1000.0),
    Param("direction", "enum", "闭合的线绕哪个方向画", default="不管", choices=("不管", "顺时针", "逆时针")),
    Param("wobble", "float", "手抖的像素", default=0.0, min=0.0, max=100.0),
    Param("wobble_length", "float", "手抖一个来回的像素", default=40.0, min=1.0, max=5000.0),
    Param("uneven", "float", "每一笔粗细不一的程度", default=0.0, min=0.0, max=1.0),
    Param("copies", "int", "每条线重复画几笔", default=1, min=1, max=12),
    Param("spread", "float", "重复的笔错开的像素", default=1.5, min=0.0, max=100.0),
    Param("dash", "float", "虚线每段的像素；0 为实线", default=0.0, min=0.0, max=1000.0),
    Param("dash_gap", "float", "虚线空开的像素", default=6.0, min=0.0, max=1000.0),
    Param("dash_start", "float", "虚线从第几个像素开始", default=0.0, min=-1000.0, max=1000.0),
    Param("dash_vary", "float", "虚线长短和间隔不一的程度", default=0.0, min=0.0, max=1.0),
    Param("near", "float", "从这个距离开始变细变淡", default=0.0, min=0.0, max=1e6),
    Param("far", "float", "到这个距离变到头；不大于 near 就不变", default=0.0, min=0.0, max=1e6),
    Param("far_width", "float", "变到头时剩多少粗细", default=0.4, min=0.0, max=1.0),
    Param("far_opacity", "float", "变到头时剩多少不透明度", default=1.0, min=0.0, max=1.0),
    Param("far_curve", "float", "变得多快：1 为均匀，大于 1 先慢后快", default=1.0, min=0.05, max=20.0),
    Param("measure", "str", "距离从这个物体量起；留空为相机", default=""),
    Param("width_map", "str", "用这个顶点组或属性（0 到 1）控制粗细", default=""),
    Param("color_map", "str", "用这个颜色属性作线色", default=""),
    Param("width_image", "path", "用这张图控制粗细，白的地方最粗", default=""),
    Param("color_image", "path", "用这张图作线色", default=""),
    Param("uv", "str", "上面两张图用哪层 UV", default="UVMap"),
    Param("color_vary", "float", "每一笔颜色不一的程度", default=0.0, min=0.0, max=1.0),
    Param("brush", "enum", "笔刷", default="平滑", choices=pencil_brush.BRUSHES),
    Param("brush_map", "path", "自己的笔触图，横向沿着线走；写了就代替笔刷", default=""),
    Param("brush_length", "float", "笔触图沿线拉长的倍数", default=1.0, min=0.01, max=100.0),
    *pencil_more.PARAMS,
    Param("redraw", "int", "每隔几帧重画一次，手抖和错开跟着变；0 为不变", default=0, min=0, max=1000),
    Param("seed", "int", "随机种子", default=0, min=0, max=100000),
)

_LINES = (
    Param("name", "str", "线集的名字；同名就改那个线集", default="主线"),
    Param("objects", "str", "物体名，逗号分隔；留空为全部网格，被别的线集点名的物体除外", default=""),
    Param("materials", "str", "只在这些材质上画，逗号分隔；别的线集不再画它们", default=""),
    _px("outline", "外轮廓", 2.4),
    _px("inner", "内轮廓", 1.5),
    _px("intersection", "相交线", 1.3),
    _px("hard", "硬边（平直着色或标了锐边的棱）", 1.2),
    _px("fold", "折角（按 fold_min 到 fold_max，平滑的面也算）", 0.0),
    _px("material", "材质分界", 1.2),
    _px("marked", "标了 Freestyle 的边", 1.5),
    _px("wire", "线框，所有的边；网格有布尔属性 pencil_wire_edge 时只画它为真的边", 0.0),
    Param(
        "pens",
        "str",
        "给某几种线换笔，如 外轮廓=粗笔,隐藏线=虚笔；笔用 lookdev.pencil_pen 做",
        default="",
    ),
    Param("open_outline", "bool", "没有厚度的面，边算不算外轮廓", default=True),
    Param("open_inner", "bool", "没有厚度的面，边算不算内轮廓", default=True),
    Param("self_intersection", "bool", "一个物体自己穿过自己的地方画不画相交线", default=True),
    _angle("fold_min", "折角从多大开始算；0 为平的", 0.54),
    _angle("fold_max", "折角到多大为止", 3.14159),
    Param("merge", "bool", "把线集里的物体当成一个整体算外轮廓", default=False),
    Param("groups", "str", "集合名，逗号分隔；每个集合里的物体当成一个整体算外轮廓", default=""),
    Param("weld", "bool", "不同物体的线首尾相接时连成一笔", default=False),
    Param("link", "float", "断开不到这么多像素的线头接起来", default=2.0, min=0.6, max=100.0),
    Param("see_through", "str", "材质名，逗号分隔；被它们挡住的线照样当看得见的画，用于玻璃", default=""),
    Param("no_intersection", "str", "材质名，逗号分隔；它们上面不画相交线", default=""),
    Param("hidden", "float", "被挡住的线，粗细是看得见的几倍；0 为不画", default=0.0, min=0.0, max=10.0),
    Param(
        "hidden_lines",
        "str",
        "被挡住的线画哪几种、各多粗，如 外轮廓=2,硬边=1；留空就和看得见的一样，粗细乘 hidden",
        default="",
    ),
    Param("layer", "int", "叠放次序，大的线集画在上面；一样大时后做的在上面", default=0, min=-1000, max=1000),
    Param("apart", "bool", "正常渲染里不出现，只有 lookdev.pencil_render 才画", default=False),
    Param("hidden_dash", "float", "被挡住的线每段虚线的像素；0 为实线", default=8.0, min=0.0, max=1000.0),
    Param("mask_hidden", "bool", "这个线集的物体挡住别的线集的隐藏线", default=False),
    Param("on", "bool", "画不画这个线集；关掉时设置还留着", default=True),
    Param(
        "priority", "int", "优先：大于 0 时，它的物体别的线集不再画，数大的先挑", default=0, min=0, max=100
    ),
    Param("number", "int", "线集编号，单独出线时按它挑", default=1, min=1, max=8),
    *_PEN,
)

for _op in (
    Operation(
        id="lookdev.pencil_lines",
        label="线集勾线",
        description="按 Pencil+ 的办法勾线：一个线集管一组物体或材质，外轮廓、内轮廓、相交、硬边、折角、"
        "材质分界、选定边各有粗细，粗细按像素算；有笔压、手抖、重复笔触、虚线、笔刷、"
        "远近变细、线色随表面走。多次调用不同名字就有多个线集。按当前相机计算，替换描边壳和笔触勾线",
        params=_LINES,
        run=_lines,
    ),
    Operation(
        id="lookdev.pencil_pen",
        label="备一支笔",
        description="做一支有名字的笔：颜色、粗细、笔压、手抖、虚线、笔刷。线集的 pens 里写 外轮廓=名字，"
        "那种线就用这支笔。同名就改那支笔，用着它的线跟着变",
        params=(
            Param("name", "str", "笔的名字", default="细笔"),
            Param("width", "float", "粗细，像素；0 为用线集里那种线的粗细", default=0.0, min=0.0, max=200.0),
            *_PEN,
        ),
        run=_pen,
    ),
    Operation(
        id="lookdev.pencil_remove",
        label="去掉线集",
        description="去掉一个线集；不写名字时去掉场景里全部线集",
        params=(Param("name", "str", "线集的名字", default=""),),
        run=_remove,
    ),
    Operation(
        id="lookdev.pencil_render",
        label="单独出线",
        description="只出线，底是透明的，可挑线集、编号和种类；PNG 供合成，SVG 按线集和种类分组",
        params=(
            Param("format", "enum", "存成什么", default="PNG", choices=("PNG", "SVG")),
            Param("sets", "str", "线集的名字，逗号分隔；留空为全部", default=""),
            Param("number", "int", "只出这个编号的线集；0 为不限", default=0, min=0, max=8),
            Param("kinds", "str", "线的种类，如 外轮廓,相交；留空为全部", default=""),
            Param("depth", "bool", "线用灰度表示远近，近处白远处黑；只对 PNG", default=False),
            Param("depth_near", "float", "多近算白", default=0.0, min=0.0, max=1e6),
            Param("depth_far", "float", "多远算黑", default=20.0, min=0.0, max=1e6),
            Param("background", "str", "垫一个底色 #RRGGBB；留空为透明", default=""),
            Param(
                "which",
                "enum",
                "看得见的线还是被挡住的线",
                default="全部",
                choices=("全部", "看得见的", "被挡住的"),
            ),
        ),
        run=_render,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.pencil_zones",
        label="多级色阶材质",
        description="把受光分成几块平涂的颜色，边界可以是整齐的，也可以有笔触的毛边；暗部可以排线，"
        "每一笔有长短、轻重和尖头，越暗的色阶叠得越多。只在 EEVEE 里有效",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中物体", default=""),
            Param("zones", "int", "色阶的级数，写了 cuts 时以 cuts 为准", default=3, min=2, max=8),
            Param("cuts", "str", "各级分界，0 到 1 从暗到亮，逗号分隔；0.5 是侧对主光的地方", default=""),
            Param("colors", "str", "各级颜色 #RRGGBB，从暗到亮，乘在底色上；留空按 shade 自动分", default=""),
            Param("shade", "str", "最暗一级乘在底色上的颜色", default=SHADE),
            Param("softness", "float", "分界的柔化；0 为硬边", default=0.0, min=0.0, max=0.5),
            Param("highlight", "float", "高光点的大小；0 为没有", default=0.25, min=0.0, max=1.0),
            Param("edge", "float", "分界毛边的幅度", default=0.0, min=0.0, max=1.0),
            Param("edge_size", "float", "毛边的粗细，像素", default=6.0, min=0.1, max=1000.0),
            Param(
                "edge_stretch",
                "float",
                "毛边顺着笔触方向拉长的倍数，1 为不拉",
                default=6.0,
                min=1.0,
                max=100.0,
            ),
            Param(
                "stroke_size", "float", "排线每一笔的粗细，像素；0 为不排线", default=0.0, min=0.0, max=100.0
            ),
            Param("stroke_space", "float", "排线的间距，像素", default=5.0, min=0.5, max=1000.0),
            Param("stroke_length", "float", "每一笔的长度，像素", default=70.0, min=1.0, max=10000.0),
            Param(
                "stroke_angle", "float", "排线的方向，0 为横", default=0.9, min=-6.3, max=6.3, subtype="ANGLE"
            ),
            Param(
                "stroke_cross",
                "float",
                "下一级色阶的排线转过的角度",
                default=1.2,
                min=-3.2,
                max=3.2,
                subtype="ANGLE",
            ),
            Param("stroke_sway", "float", "排线弯曲的幅度，像素", default=4.0, min=0.0, max=1000.0),
            Param("stroke_color", "str", "排线的颜色，乘在底色上", default="#5A4468"),
            Param("stroke_opacity", "float", "排线的不透明度", default=0.9, min=0.0, max=1.0),
            Param("dabs", "float", "一笔一笔铺色的程度，明暗和颜色按笔触成块", default=0.0, min=0.0, max=1.0),
            Param("dab_size", "float", "铺色每一笔的大小", default=8.0, min=0.5, max=200.0),
            Param("ragged", "float", "轮廓碎成叶片的程度，用在树丛和草上", default=0.0, min=0.0, max=2.0),
            Param("seed", "int", "随机种子", default=0, min=0, max=10000),
            Param("remove", "bool", "换回原来的材质", default=False),
        ),
        run=_zones,
    ),
    Operation(
        id="lookdev.pencil_paint",
        label="水彩和水粉画面",
        description="在合成器里把整张画面变成水彩（颜料浓淡、边缘积色、渗色、手抖、纸纹）或水粉（干笔痕、少量纸纹）。"
        "接在已有的后处理后面，去掉时别的后处理不变。吉卜力式的背景用水粉，配 pencil_zones 的 dabs 铺色",
        params=(
            Param("style", "enum", "画法", default="水彩", choices=(*pencil_paint.STYLES, "去掉")),
            _times("tremor", "形状的手抖"),
            _times("bleed", "颜色互相渗开"),
            _times("edge", "边缘积色"),
            _times("uneven", "颜料浓淡不匀"),
            _times("grain", "纸纹里的颗粒"),
            _times("dilute", "掺水，露出纸色"),
            _times("pure", "薄涂时颜色更纯"),
            _times("dry", "干笔痕"),
            _times("smear", "碎点并成笔触（各向异性 Kuwahara）"),
            Param("paper", "float", "纸的颜色和纹理", default=1.0, min=0.0, max=1.0),
            Param(
                "border",
                "float",
                "四周留白的宽度，像素（按 480 高的画面算）",
                default=0.0,
                min=0.0,
                max=200.0,
            ),
            Param("amount", "float", "整体强度", default=1.0, min=0.0, max=1.0),
        ),
        run=_paint,
    ),
):
    REGISTRY.add(_op)
