# SPDX-License-Identifier: GPL-3.0-only
"""Operations on the material of zones: put it on, share positions and colours, give its zones as passes."""

from __future__ import annotations

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import (
    cel_nodes,
    cel_surface,
    material_post,
    pencil_ops,
    pencil_zones,
    toon,
    toon_nodes,
    toon_ops,
    zone_material,
)

KINDS = ("球面图", "全景图")
MAPS = ("highlight_map", "zone_normal", "highlight_normal", "mirror_map", "offset_map")


def _list(text):
    return [x.strip() for x in text.replace("，", ",").split(",") if x.strip()]


def _numbers(text, count, default, name, low=0.0, high=1.0, kind=float):
    """One number for every zone; one alone counts for all."""
    try:
        found = [kind(x) for x in _list(text)]
    except ValueError:
        raise ValueError(f"{name} 要写成逗号分隔的数，从暗到亮；看不懂：{text}") from None
    if not found:
        return list(default)
    if len(found) == 1:
        found *= count
    if len(found) != count:
        raise ValueError(f"有 {count} 个 Zone，{name} 写了 {len(found)} 个")
    if any(not low <= x <= high for x in found):
        raise ValueError(f"{name} 要在 {low:g} 到 {high:g} 之间")
    return found


def _spans(text, count):
    pieces = _list(text)
    if not pieces:
        return [(k / count, (k + 1) / count) for k in range(count)]
    try:
        spans = [tuple(float(x) for x in p.split("-")) for p in pieces]
        flat = [x for low, high in spans for x in (low, high)]
    except ValueError:
        raise ValueError(f"positions 要写成 0-0.4,0.5-1，从暗到亮；看不懂：{text}") from None
    if len(spans) != count:
        raise ValueError(f"有 {count} 个 Zone，positions 写了 {len(spans)} 段")
    if flat != sorted(flat) or flat[0] < 0 or flat[-1] > 1:
        raise ValueError("positions 要在 0 到 1 之间，从小到大，不能重叠；两段之间留空就是过渡")
    return spans


def _colors(text, count, shade):
    found = _list(text)
    if found and len(found) != count:
        raise ValueError(f"有 {count} 个 Zone，colors 写了 {len(found)} 个")
    if found:
        return [toon_ops._hex(c) for c in found]
    dark = toon.linear(shade)
    shares = [k / max(count - 1, 1) for k in range(count)] if count > 1 else [1.0]
    return [toon_nodes.scene_color((*(d + (1 - d) * s for d in dark[:3]), 1.0)) for s in shares]


def _maps(text, count):
    """`1=格子.png, 3=纸.png*0.5` as {zone: (path, amount)}."""
    out = {}
    for piece in _list(text):
        number, _, file = piece.partition("=")
        file, _, much = file.partition("*")
        try:
            number, much = int(number), float(much or 1.0)
        except ValueError:
            raise ValueError(f"maps 要写成 1=图片路径*强度，逗号分隔；看不懂：{piece}") from None
        if not 1 <= number <= count:
            raise ValueError(f"maps 里的 Zone {number} 不存在，共 {count} 个")
        cel_surface._path(file.strip())
        out[number] = (file.strip(), much)
    return out


def _source(mat):
    return mat.get(zone_material.SOURCE) if zone_material.node_of(mat) else mat


def _table(v):
    """Everything that is written per zone. A shared group that is there already says how many there are."""
    count, trees = v["zones"], {}
    for key, kind, written in (
        ("position_group", "位置", v["positions"]),
        ("color_group", "颜色", v["colors"]),
    ):
        name = v[key].strip()
        tree = bpy.data.node_groups.get(f"{zone_material.NODE} {kind} · {name}") if name else None
        if tree is not None and not written.strip():
            size = zone_material.size_of(tree) // (2 if kind == "位置" else 1)
            if size != count:
                raise ValueError(f"{key} “{name}”有 {size} 个 Zone，这里要 {count} 个；把 zones 写成 {size}")
            trees[key] = tree
    return trees


def _paint(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    if v["remove"]:
        return _strip(ctx, objects)
    toon_ops.check_slots(objects)
    count = v["zones"]
    trees = _table(v)
    spans, paints = _spans(v["positions"], count), _colors(v["colors"], count, v["shade"])
    maps = _maps(v["maps"], count)
    style = {
        "on": [bool(x) for x in _numbers(v["on"], count, [1] * count, "on", kind=int)],
        "amounts": _numbers(v["amounts"], count, [1.0] * count, "amounts"),
        "ids": _numbers(
            v["ids"], count, [min(k + 1, 8) for k in range(count)], "ids", 1, zone_material.IDS, int
        ),
        "maps": {k: much for k, (_, much) in maps.items()},
        "blend": v["highlight_blend"],
        "simplify": v["simplify"],
    }
    lamp_ids = _list(v["lamp_ids"])
    style["lamp_ids"] = {int(x) for x in lamp_ids} if lamp_ids else set(range(1, zone_material.IDS + 1))
    for name in MAPS:
        if v[name].strip():
            cel_surface._path(v[name])
    toon_ops._ensure_light(ctx)
    ends = zone_material.ruler(ctx.scene, ctx.scene.objects.get(toon_ops.SUN))
    style["ends"] = [v[key] if v[key] >= 0 else ends[k] for k, key in enumerate(("dark", "bright"))]
    if style["ends"][0] >= style["ends"][1]:
        raise ValueError("dark 要比 bright 小")
    ctx.scene.view_settings.view_transform = "Standard"
    made, gone = {}, {}
    for obj in objects:
        if obj.type == "MESH" and v["simplify"] > 0:
            middle = sorted(obj.dimensions)[1] / max(max(map(abs, obj.matrix_world.to_scale())), 1e-9)
            cel_nodes.set_form(obj, v["simplify"] * middle)
        if not obj.material_slots:
            obj.data.materials.append(None)
        for index, current in enumerate(toon_ops._materials(obj)):
            source = _source(current)
            if source not in made:
                made[source] = _material(source, v, style, trees, spans, paints, maps)
                if how := material_post.settings_of(current):
                    material_post.lay(made[source], how)
            if current is not None and source is not None and source is not current:
                gone[current.name] = source.name
            toon_ops._show(obj, index, made[source])
    pencil_ops.refresh(ctx, gone)
    names = [m.name for m in made.values()]
    return Result(True, f"{len(objects)} 个物体换成 {count} 个 Zone 的色阶材质", {"materials": names})


def _material(source, v, style, trees, spans, paints, maps):
    name = source.name if source else "色阶材质"
    mat = source.copy() if source else bpy.data.materials.new(name)
    mat.name = f"色阶材质·{name}"
    how = material_post.strip(mat)
    if source:
        mat[zone_material.SOURCE] = source
    tree, own = mat.node_tree, mat.name
    place = trees.get("position_group") or zone_material.positions(v["position_group"].strip() or own, spans)
    paint = trees.get("color_group") or zone_material.colors(v["color_group"].strip() or own, paints)
    old = toon_ops.npr_node(mat) or pencil_zones.zone_node(mat) or cel_nodes.cel_node(mat)
    old = old or next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    node = tree.nodes.new("ShaderNodeGroup")
    node.name = node.label = zone_material.NODE
    node.node_tree = zone_material.group(name, style, place, paint)
    if old is not None:
        base = "Base Color" if "Base Color" in old.inputs else "Base"
        for theirs, ours in ((base, "Base Color"), ("Alpha", "Alpha")):
            toon_ops._carry(tree, old.inputs[theirs], node.inputs[ours])
    t = cel_surface._Before(tree)
    for socket, value in (
        ("Dark", style["ends"][0]),
        ("Bright", style["ends"][1]),
        ("Highlight Color", toon_ops._hex(v["highlight_color"])),
        ("Highlight Amount", v["highlight_amount"]),
        ("Highlight Level", v["highlight_level"]),
        ("Glossiness", v["glossiness"]),
        ("Sharpness", v["sharpness"]),
        ("Reflection Amount", v["mirror"]),
        ("Offset Amount", v["offset_amount"]),
        ("Offset Middle", v["offset_middle"]),
        ("Lamp Amount", v["lamp_amount"]),
        ("Lamp Replace", v["lamp_replace"]),
        ("Lamp Color", toon_ops._hex(v["lamp_color"])),
    ):
        node.inputs[socket].default_value = value
    for number, (file, _) in maps.items():
        t.put(node.inputs[f"Map {number}"], t.picture(file))
    if v["highlight_map"].strip():
        t.put(node.inputs["Highlight Color"], t.picture(v["highlight_map"]))
    for name, socket in (("zone_normal", "Zone Normal"), ("highlight_normal", "Highlight Normal")):
        if v[name].strip():
            values = {"Color": t.picture(v[name], True), "Strength": v["normal_strength"]}
            t.put(node.inputs[socket], t.node("ShaderNodeNormalMap", values).outputs[0])
    if v["offset_map"].strip():
        grey = t.node("ShaderNodeRGBToBW", {0: t.picture(v["offset_map"], True)}).outputs[0]
        t.put(node.inputs["Offset Map"], grey)
    if v["mirror_map"].strip():
        t.put(node.inputs["Reflection"], cel_surface._mirrored(t, v["mirror_map"], v["mirror_kind"]))
    tree.links.new(node.outputs[0], toon_ops._output(tree).inputs["Surface"])
    if how:
        material_post.lay(mat, how)
    return mat


def _strip(ctx, objects):
    count, gone = 0, {}
    for obj in objects:
        cel_nodes.set_form(obj, None)
        for index, mat in enumerate(toon_ops._materials(obj)):
            if zone_material.node_of(mat):
                source = mat.get(zone_material.SOURCE)
                if source:
                    gone[mat.name] = source.name
                toon_ops._put_back(obj, index, source)
                count += 1
    pencil_ops.refresh(ctx, gone)
    return Result(True, f"已还原 {count} 个材质槽", {"slots": count})


def _elements(ctx, v):
    layer = ctx.view_layer
    if v["remove"]:
        return Result(True, f"去掉了 {zone_material.drop_passes(layer)} 个通道")
    ids = set()
    for obj in ctx.scene.objects:
        for mat in toon_ops._materials(obj) if hasattr(obj, "material_slots") else ():
            if node := zone_material.node_of(mat):
                names = [n.aov_name for n in node.node_tree.nodes if n.type == "OUTPUT_AOV"]
                ids |= {int(n[5:]) for n in names if n[5:].isdigit()}
    if not ids:
        raise ValueError("场景里没有色阶材质，请先运行 lookdev.pencil_material")
    names = zone_material.add_passes(layer, ids)
    return Result(True, f"{len(names)} 组通道已打开，存成多层 EXR 就在里面", {"passes": names})


def _share(name, text, default=0.0, **more):
    return Param(name, "float", text, default=default, min=0.0, max=1.0, **more)


def _end(name, text):
    return Param(name, "float", text, default=-1.0, min=-1.0, max=100.0)


def _text(name, text):
    return Param(name, "str", text, default="")


def _file(name, text):
    return Param(name, "path", text, default="")


for _op in (
    Operation(
        id="lookdev.pencil_material",
        label="色阶材质",
        description="照 Pencil+ 4 Material 的办法：全部灯光、影子和环境光合成一条明暗标尺，切成最多 16 个 Zone，"  # noqa: E501
        "每个有起止位置、颜色、强度、贴图和编号，两段之间留空就是过渡。高光、反射、法线、明暗偏移、灯光色各自能调。"
        "position_group、color_group 写同一个名字的材质共用位置或颜色，改一处全变",
        params=(
            _text("objects", "物体名，逗号分隔；空着为选中的"),
            Param("zones", "int", "Zone 的个数", default=3, min=1, max=zone_material.MOST),
            _text("positions", "每个 Zone 的起止位置，从暗到亮，如 0-0.4,0.5-0.8,0.8-1；空着为平分"),
            _text("colors", "每个 Zone 的颜色，和底色相乘，从暗到亮；空着为从 shade 到白"),
            _end("dark", "阴影里量到多亮算标尺的 0；-1 为按环境光自动量，填 0 就是环境光全算进去"),
            _end("bright", "多亮算标尺的 1；-1 为按主光自动量"),
            Param("shade", "str", "colors 空着时最暗那级的颜色", default=pencil_ops.SHADE),
            _text("amounts", "每个 Zone 颜色的强度，0 到 1；只写一个数就全用它"),
            _text("on", "每个 Zone 上不上色，1 或 0；0 就露出底色"),
            _text("ids", "每个 Zone 的编号，1 到 8，分通道出图用；空着为从暗到亮 1、2、3"),
            _text("maps", "Zone 的贴图，如 1=格子.png*0.5,3=纸.png；星号后面是强度"),
            _text("position_group", "位置组的名字；同名的材质共用一套位置"),
            _text("color_group", "颜色组的名字；同名的材质共用一套颜色"),
            Param("highlight_color", "str", "高光颜色 #RRGGBB", default="#FFFFFF"),
            _file("highlight_map", "高光颜色的贴图"),
            Param(
                "highlight_blend",
                "enum",
                "高光怎么叠上去",
                default="正常",
                choices=tuple(zone_material.BLENDS),
            ),
            _share("highlight_amount", "高光的不透明度", 1.0),
            _share("highlight_level", "高光强度；0 为没有", 0.8),
            _share("glossiness", "光泽度，越大高光越小", 0.5),
            _share("sharpness", "高光边缘的锐利程度，1 为硬边", 1.0),
            _file("zone_normal", "色阶用的法线图"),
            _file("highlight_normal", "高光用的法线图"),
            Param("normal_strength", "float", "法线图的强度", default=1.0, min=0.0, max=10.0),
            _file("mirror_map", "反射图"),
            Param("mirror_kind", "enum", "反射图是哪种", default="球面图", choices=("球面图", "全景图")),
            _share("mirror", "反射的强度"),
            _file("offset_map", "明暗偏移图：亮处更容易进亮的 Zone，暗处相反"),
            _share("offset_amount", "明暗偏移的强度"),
            _share("offset_middle", "偏移图里多亮算不偏移", 0.5),
            _share("lamp_amount", "颜色跟着灯光变色的程度"),
            _share("lamp_replace", "用 lamp_color 代替场景灯光颜色的程度"),
            Param("lamp_color", "str", "代替用的灯光颜色 #RRGGBB", default="#FFFFFF"),
            _text("lamp_ids", "灯光颜色只作用于这些编号；空着为全部"),
            _share("simplify", "影子概括：不跟着多大的起伏走，占物体的比例"),
            Param("remove", "bool", "去掉，还原原来的材质", default=False),
        ),
        run=_paint,
    ),
    Operation(
        id="lookdev.pencil_elements",
        label="色阶分通道",
        description="把色阶材质每个编号的颜色和范围、高光各开成渲染通道，存多层 EXR 时一起存进去",
        params=(Param("remove", "bool", "关掉这些通道", default=False),),
        run=_elements,
    ),
):
    REGISTRY.add(_op)
