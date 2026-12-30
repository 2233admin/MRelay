# SPDX-License-Identifier: GPL-3.0-only
"""Materials out of slabs, laid on each other and side by side.

The idea is that of Unreal's Substrate, from Epic's public documentation; the nodes are our own. A slab is a
sheet of matter: it throws some light back at its face, some out of its body, and lets the rest through. Each
slab is handed the light that got past those above, and hands on what is left. So all of them can simply be
added up, no pile gives back more than it gets, and what is left under the last one is what one sees through.

    above -> [slab] -> left -> [slab] -> left -> ... -> see-through

Side by side is the same sum: a mask shares the light out between two slabs.
"""

import re

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, eye_tears, real_size, tear, toon_nodes, toon_ops, weave, wet

SLAB, VERSION = "MRelay 板", 4
MARK, OLD = "mrelay_layers", "mrelay_layers_old"
SOCKETS = (  # name, kind, value, highest
    ("上面透过", "Color", (1, 1, 1, 1), None),
    ("Base Color", "Color", (0.5, 0.5, 0.5, 1), None),
    ("Normal", "Vector", (0, 0, 1), None),
    ("盖住", "Float", 1.0, 1.0),
    ("斜着变浓", "Float", 0.0, 4.0),
    ("反光", "Color", (0.04, 0.04, 0.04, 1), None),
    ("粗糙", "Float", 0.5, 1.0),
    ("拉长", "Float", 0.0, 1.0),
    ("厚", "Float", 1.0, 1000.0),
    ("透过色", "Color", (0, 0, 0, 1), None),
    ("绒毛", "Float", 0.0, 1.0),
    ("绒毛色", "Color", (1, 1, 1, 1), None),
    ("绒毛粗糙", "Float", 0.4, 1.0),
    ("散射", "Float", 0.0, 1.0),
    ("散射深", "Float", 0.004, 1000.0),
    ("横着线", "Vector", (0, 0, 0), None),
    ("散射比", "Vector", (1.0, 0.37, 0.19), None),  # skin: red goes farthest
)


def _grey(x):
    return (x, x, x, 1)


# A slab: what is not the default. Thickness in mm; the colour that gets through is that of one mm.
SLABS = {
    "皮肤": {"Base Color": (0.76, 0.43, 0.31, 1), "反光": _grey(0.028), "粗糙": 0.45, "散射": 1.0},
    "棉线": {"Base Color": (0.72, 0.68, 0.6, 1), "粗糙": 0.85, "绒毛": 0.35, "绒毛粗糙": 0.5},
    "丝线": {"Base Color": (0.42, 0.02, 0.035, 1), "反光": _grey(0.12), "粗糙": 0.32, "拉长": 0.8},
    "靛蓝线": {"Base Color": (0.04, 0.066, 0.145, 1), "粗糙": 0.8, "绒毛": 0.15},
    "白线": {"Base Color": (0.62, 0.6, 0.55, 1), "粗糙": 0.85, "绒毛": 0.2},
    "麻线": {"Base Color": (0.5, 0.41, 0.28, 1), "粗糙": 0.7, "拉长": 0.4, "绒毛": 0.2},
    "毛线": {"Base Color": (0.02, 0.023, 0.036, 1), "反光": _grey(0.02), "粗糙": 0.9, "绒毛": 0.45}
    | {"绒毛色": (0.4, 0.43, 0.52, 1), "绒毛粗糙": 0.45},
    "泡沫": {"Base Color": (0.95, 0.955, 0.96, 1), "反光": _grey(0.03), "粗糙": 0.25, "散射": 0.8}
    | {"散射比": (1.0, 1.0, 1.0)},
    "酸奶": {"Base Color": (0.93, 0.9, 0.84, 1), "反光": _grey(0.03), "粗糙": 0.2, "散射": 0.9}
    | {"散射比": (1.0, 0.9, 0.75)},
    "巧克力酱": {"Base Color": (0.07, 0.022, 0.009, 1), "反光": _grey(0.045), "粗糙": 0.13},
    "蜂蜜": {"Base Color": (0.62, 0.2, 0.008, 1), "反光": _grey(0.04), "粗糙": 0.05, "散射": 0.5}
    | {"厚": 2.0, "透过色": (0.97, 0.78, 0.26, 1)},
    "粘液": {"Base Color": (0.16, 0.5, 0.05, 1), "反光": _grey(0.03), "粗糙": 0.05, "散射": 0.5}
    | {"厚": 2.0, "透过色": (0.8, 0.96, 0.55, 1), "散射比": (0.5, 1.0, 0.4)},
    "丝绒": {"Base Color": (0.045, 0.008, 0.06, 1), "反光": _grey(0.01), "粗糙": 0.9, "绒毛": 1.0}
    | {"绒毛色": (0.8, 0.45, 0.95, 1), "绒毛粗糙": 0.5},
    "尼龙纱": {"Base Color": (0.085, 0.078, 0.1, 1), "反光": _grey(0.06), "粗糙": 0.32, "拉长": 0.6}
    | {"盖住": 0.94, "绒毛": 0.5, "绒毛色": (0.32, 0.33, 0.4, 1), "绒毛粗糙": 0.4},
    "黑丝线": {"Base Color": (0.012, 0.01, 0.015, 1), "反光": _grey(0.05), "粗糙": 0.35, "绒毛": 0.12}
    | {"盖住": 0.5, "斜着变浓": 1.3},
    "皮革": {"Base Color": (0.16, 0.06, 0.025, 1), "反光": _grey(0.045), "粗糙": 0.42},
    "清漆": {"反光": _grey(0.04), "粗糙": 0.04, "厚": 0.05, "透过色": _grey(1.0)},
    "水膜": {"反光": _grey(0.02), "粗糙": 0.06, "厚": 0.2, "透过色": _grey(1.0)},
    "有色漆": {
        "Base Color": _grey(0.0),
        "反光": _grey(0.04),
        "粗糙": 0.05,
        "厚": 0.4,
        "透过色": (0.9, 0.03, 0.02, 1),
    },
    "油漆": {"Base Color": (0.05, 0.28, 0.3, 1), "粗糙": 0.35},
    "铁": {"Base Color": (0, 0, 0, 1), "反光": (0.56, 0.54, 0.51, 1), "粗糙": 0.38},
    "锈": {"Base Color": (0.2, 0.055, 0.015, 1), "粗糙": 0.95, "反光": _grey(0.02)},
    "金": {"Base Color": (0, 0, 0, 1), "反光": (1.0, 0.71, 0.29, 1), "粗糙": 0.25},
    "灰尘": {"Base Color": (0.42, 0.38, 0.32, 1), "反光": _grey(0.0), "粗糙": 1.0, "绒毛": 0.4},
}
WEAVES = {"平纹": (2, 1, 1), "斜纹": (3, 2, 1), "缎纹": (5, 4, 2)}  # round, of them on top, step
KNIT, YARN = "针织", 0.15  # its thread, as a share of a stitch, from the middle to the edge
THREAD = {"平纹": 0.3, "斜纹": 0.5, "缎纹": 0.15, KNIT: 0.3}  # mm from one to the next
FLAT = {"缎纹": (0.3, 0.3)}  # untwisted silk lies flat: how round, how much its fibres stand out
LOOSE = {"亚麻布": 0.18, "纱布": 0.5}  # how much of that is gap
SPREADS = ("斑驳", "落灰")
SHARES = (*WEAVES, KNIT, *SPREADS)
PILES = {  # from the top down; a mask in front of a bracket sets what is in it side by side
    "棉布": "平纹(棉线|棉线)",
    "牛仔布": "斜纹(靛蓝线|白线)",
    "绸缎": "缎纹(丝线|丝线)",
    "呢子": "斜纹(毛线|毛线)",
    "亚麻布": "平纹(麻线|麻线)",
    "纱布": "平纹(白线|白线)",
    "天鹅绒": "丝绒",
    "湿棉布": "水膜 > 平纹(棉线|棉线)",
    "旧皮革": "落灰(灰尘|) > 皮革",
    "糖果漆": "清漆 > 有色漆 > 铁",
    "掉漆": "斑驳(油漆|锈) > 铁",
    "黑丝袜": "针织(尼龙纱|)",
    "黑丝和皮肤": "针织(尼龙纱|) > 皮肤",
}


def slab_group():
    group, new = toon_nodes._group(SLAB, "ShaderNodeTree", VERSION)
    if not new:
        return group
    for name, kind, value, high in SOCKETS:
        span = {} if high is None else {"low": 0.0, "high": high}
        toon_nodes._socket(group, name, f"NodeSocket{kind}", default=value, **span)
    toon_nodes._socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    toon_nodes._socket(group, "剩下", "NodeSocketColor", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    above, normal = i["上面透过"], i["Normal"]
    view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
    face = m("MAXIMUM", m("ABSOLUTE", vec("DOT_PRODUCT", normal, view)), 0.08)
    # Threads stand up: at a slant more of them are in the way.
    way = m("MULTIPLY_ADD", m("SUBTRACT", m("DIVIDE", 1.0, face), 1.0), i["斜着变浓"], 1.0)
    cover = m("SUBTRACT", 1.0, m("POWER", m("SUBTRACT", 1.0, m("MINIMUM", i["盖住"], 1.0)), way))
    cover = vec("SCALE", above, cover)
    past = vec("SUBTRACT", above, cover)
    # At its face (Schlick; a rough face has less of the bright rim).
    rim = m("MULTIPLY", m("POWER", m("SUBTRACT", 1.0, face), 5.0), m("SUBTRACT", 1.0, i["粗糙"]))
    lit = m("GREATER_THAN", vec("DOT_PRODUCT", i["反光"], (1.0, 1.0, 1.0)), 0.0)
    back = t.mix(m("MULTIPLY", rim, lit), i["反光"], (1.0, 1.0, 1.0, 1.0))
    into = vec("MULTIPLY", cover, vec("SUBTRACT", (1.0, 1.0, 1.0), back))
    # Through its body (Beer): the longer the way, the more is lost, each colour by itself.
    bent = m("SQRT", m("SUBTRACT", 1.0, m("DIVIDE", m("SUBTRACT", 1.0, m("MULTIPLY", face, face)), 2.25)))
    path = m("DIVIDE", i["厚"], bent)
    parts = t.node("ShaderNodeSeparateColor", {0: i["透过色"]}).outputs
    clear = t.node("ShaderNodeCombineColor", {k: m("POWER", parts[k], path) for k in range(3)}).outputs[0]
    through = vec("MULTIPLY", into, clear)
    body = vec("SUBTRACT", into, through)
    # Fuzz takes its share before the body gets any, most of it where one looks along the hairs.
    edge = m("SUBTRACT", 1.0, face)
    hairs = m("MULTIPLY", i["绒毛"], m("MULTIPLY_ADD", m("MULTIPLY", edge, edge), 0.9, 0.1))
    fuzz = vec("SCALE", vec("MULTIPLY", body, i["绒毛色"]), hairs)
    paint = vec("MULTIPLY", body, i["Base Color"])
    paint = vec("SCALE", paint, m("SUBTRACT", 1.0, hairs))
    deep = vec("SCALE", paint, i["散射"])
    flat = vec("SUBTRACT", paint, deep)
    given = {"Normal": normal}
    shine = {"Color": vec("MULTIPLY", cover, back), "Roughness": i["粗糙"], "Anisotropy": i["拉长"]}
    # Light spreads across a thread, not along it. Without threads, whatever the surface has.
    plain = t.node("ShaderNodeTangent").outputs[0]
    threads = m("GREATER_THAN", vec("LENGTH", i["横着线"]), 0.0)
    shine["Tangent"] = t.either(threads, plain, i["横着线"])
    inside = {"Color": deep, "Scale": i["散射深"], "Radius": i["散射比"]}
    velvet = {"Base Color": (0, 0, 0, 1), "Specular IOR Level": 0.0, "Sheen Weight": 1.0}
    velvet |= {"Sheen Tint": fuzz, "Sheen Roughness": i["绒毛粗糙"]}
    parts = (
        t.node("ShaderNodeBsdfDiffuse", {"Color": flat} | given),
        t.node("ShaderNodeSubsurfaceScattering", inside | given),
        # Not the sheen node: Eevee takes that for plain paint, up to 16 times too bright. It has the real
        # thing only in here.
        t.node("ShaderNodeBsdfPrincipled", velvet | given),
        t.node("ShaderNodeBsdfAnisotropic", shine | given),
    )
    out = parts[0].outputs[0]
    for part in parts[1:]:
        out = t.node("ShaderNodeAddShader", {0: out, 1: part.outputs[0]}).outputs[0]
    t.node("NodeGroupOutput", {0: out, 1: vec("ADD", past, through)})
    return group


def parse(text):
    """[(mask or None, [slab, ...]), ...] from the top down, out of `清漆 > 斑驳(油漆|锈) > 铁`."""
    out = []
    for part in text.replace("（", "(").replace("）", ")").replace("》", ">").split(">"):
        part = part.strip()
        got = re.fullmatch(r"(?:(\w+)\s*\(\s*(\w*)\s*\|\s*(\w*)\s*\)|(\w+))", part)
        if not got:
            raise ValueError(f"看不懂这一层：{part or '（空）'}。写法像：清漆 > 斑驳(油漆|锈) > 铁")
        mask, a, b, alone = got.groups()
        names = [alone] if alone else [a, b]
        if wrong := [n for n in names if n and n not in SLABS]:
            raise ValueError(f"没有这种板：{'、'.join(wrong)}；现有：{'、'.join(SLABS)}")
        if mask and mask not in SHARES:
            raise ValueError(f"没有这种分布：{mask}；现有：{'、'.join(SHARES)}")
        out.append((mask, names))
    return out


def _spread(t, kind, unit):
    """A mask: 1 where the first of the two lies."""
    m = t.math
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    place = t.vec("SCALE", place, 1 / (60 * unit))  # patches of some centimetres
    noise = t.node("ShaderNodeTexNoise", {"Vector": place, "Detail": 7.0, "Roughness": 0.62}).outputs[
        "Factor"
    ]
    if kind == "斑驳":
        return t.step(noise, 0.46, 0.48)
    up = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
    return t.step(m("MULTIPLY_ADD", noise, 0.6, m("MULTIPLY", up, 0.7)), 0.35, 1.0)


def build(
    ctx,
    pile,
    objects,
    color=None,
    thread=0.0,
    holes=(),
    loose=0.0,
    light=None,
    fibre=1.0,
    worn=(1.0, 1.0, 0.0),
    rip=None,
    on_skin=False,
):
    """A material out of the pile; sizes are those of the scene."""
    unit = real_size.mm(ctx, 1.0)
    mat = bpy.data.materials.new("复合·" + " ".join(n for _, names in pile for n in names if n))
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    m, outer = t.math, t.node("ShaderNodeNewGeometry").outputs["Normal"]
    left, total, at, veil = (1.0, 1.0, 1.0, 1.0), None, 0, None

    def lay(name, above, normal, cloth=None, torn=None):
        nonlocal total, at
        given = dict(SLABS[name]) | {"散射深": 3.7 * unit}
        if color and at == 0 and name not in ("清漆", "水膜"):
            given["Base Color"] = color
        node = t.node(
            "ShaderNodeGroup", {"上面透过": above, "Normal": normal} | given, node_tree=slab_group()
        )
        node.label, node.location = name, (at * 260, -at * 60)
        if cloth:
            sun = m("SUBTRACT", 1.0, cloth["影子"])
            for key, much in (
                ("Base Color", m("MULTIPLY", cloth["深浅"], sun)),
                ("反光", m("MULTIPLY", sun, cloth.get("闪", 1.0))),
            ):
                value = tuple(node.inputs[key].default_value)
                t.put(node.inputs[key], t.vec("SCALE", value[:3], much))
            t.put(node.inputs["横着线"], cloth["横着线"])
            whole = m("SUBTRACT", 1.0, cloth["缝"])
            t.put(node.inputs["盖住"], m("MULTIPLY", whole, node.inputs["盖住"].default_value))
        if torn:
            cover = node.inputs["盖住"]
            cover = cover.links[0].from_socket if cover.is_linked else cover.default_value
            cover = m("MULTIPLY", m("ADD", cover, torn["卷边"]), torn["剩多少"], clamp=True)
            t.put(
                node.inputs["盖住"], m("MAXIMUM", cover, torn["横线"])
            )  # single threads, not knitting any more
        if total is None:
            total = node.outputs[0]
        else:
            total = t.node("ShaderNodeAddShader", {0: total, 1: node.outputs[0]}).outputs[0]
        at += 1
        return node.outputs["剩下"]

    bare = outer  # what lies under a hole swells out of it
    for level, (mask, names) in enumerate(pile):
        torn = tear.nodes(t, holes, unit, rip) if (holes or rip) and level == 0 else None
        if mask is None:
            left = lay(names[0], left, torn["Normal"] if torn else bare, torn=torn)
            continue
        cloth, normal = None, outer
        if mask in WEAVES:
            turn, top, step = WEAVES[mask]
            wide = (thread or THREAD[mask]) * unit
            how = {"一轮": turn, "经在上": top, "错开": step, "线宽": 1.0 - loose, "不匀": fibre}
            how["圆"], fine = FLAT.get(mask, (1.0, 1.0))
            how["纤维"] = fibre * fine
            how["线多密"] = max(real_size.per_uv(o) for o in objects) / wide
            if light:
                how |= {"朝灯": weave.towards(t, light), "影子": 0.75}
            cloth = t.node("ShaderNodeGroup", how, node_tree=weave.group()).outputs
            share, normal = cloth["是经线"], cloth["Normal"]
        elif mask == KNIT:
            wide = (thread or THREAD[KNIT]) * unit
            how = {"线多密": max(real_size.per_uv(o) for o in objects) / wide, "不匀": fibre}
            given = {"线粗": YARN * (1 - loose), "布一格": max(real_size.per_uv(o) for o in objects)}
            given |= {"毫米": unit} | dict(zip(("松紧", "起褶", "起球"), worn, strict=True))
            used = t.node("ShaderNodeGroup", given, node_tree=weave.worn_group()).outputs
            how |= {"线粗": used["线粗"], "Normal": used["Normal"]}
            knit = t.node("ShaderNodeGroup", how, node_tree=weave.knit_group()).outputs
            cloth = {key: knit[key] for key in ("深浅", "缝", "横着线", "闪")} | {"影子": 0.0}
            # A pill covers the holes under it and is paler than the thread: it is all loose ends.
            cloth["缝"] = m("MULTIPLY", cloth["缝"], m("SUBTRACT", 1.0, used["球"]))
            cloth["深浅"] = m("MULTIPLY", cloth["深浅"], m("MULTIPLY_ADD", used["球"], 9.0, 1.0))
            share, normal = 1.0, knit["Normal"]
            if on_skin and level == len(pile) - 1:
                own = max((SLABS[n].get("盖住", 1.0) for n in names if n), default=0.0)
                veil = weave.veil(t, used["线粗"], own)
                if torn:
                    veil = m("SUBTRACT", 1.0, m("MULTIPLY", m("SUBTRACT", 1.0, veil), torn["剩多少"]))
        else:
            share = _spread(t, mask, unit)
        rest = None
        for name, part in zip(names, (share, m("SUBTRACT", 1.0, share)), strict=True):
            some = t.vec("SCALE", left if not isinstance(left, tuple) else left[:3], part)
            some = lay(name, some, normal, cloth, torn) if name else some
            rest = some if rest is None else t.vec("ADD", rest, some)
        left = rest
        if torn:
            left, bare = t.vec("SCALE", left, torn["压影"]), torn["皮肤"]
    if veil is not None:
        left = t.vec("SCALE", left, veil)
    hole = t.node("ShaderNodeBsdfTransparent", {0: left}).outputs[0]
    total = t.node("ShaderNodeAddShader", {0: total, 1: hole}).outputs[0]
    if veil is not None:
        clear = t.node("ShaderNodeBsdfTransparent", {0: (1, 1, 1, 1)}).outputs[0]
        total = t.node("ShaderNodeMixShader", {0: weave.from_skin(t, unit), 1: total, 2: clear}).outputs[0]
    end = t.node("ShaderNodeOutputMaterial", {0: total})
    end.location = at * 260 + 300, 0
    last = [SLABS[n] for n in pile[-1][1] if n]
    if (
        holes
        or rip
        or loose
        or any(s.get("盖住", 1) < 1 or s.get("透过色", (0,))[0] > 0 for s in last)
        or "" in pile[-1][1]
    ):
        mat.surface_render_method, mat.use_transparency_overlap = "BLENDED", False
        mat.use_transparent_shadow = True
    return mat


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    if v["remove"]:
        done = 0
        for obj in objects:
            for mat in [s.material for s in obj.material_slots if s.material and MARK in s.material]:
                behind.swap([obj], mat, mat.get(OLD))
                done += 1
                if not mat.users:
                    bpy.data.materials.remove(mat)
            wet.forget(ctx, obj)
            weave.measure(obj, False)
        return Result(True, f"{done} 处换回了原来的材质", {"removed": done})
    if v["torn"] and any(not o.data.vertices for o in objects):
        raise ValueError("没有顶点的物体撕不了")
    pile = parse(v["layers"].strip() or PILES[v["preset"]])
    color = eye_tears._linear(v["color"]) if v["color"].strip() else None
    if any(k in THREAD for k, _ in pile):
        for obj in objects:
            if not obj.data.uv_layers:
                weave.wrap(obj)
    holes = tear.places(ctx, objects, v["torn"], v["hole"], v["at"], v["seed"])
    loose = v["gap"] or (0.0 if v["layers"].strip() else LOOSE.get(v["preset"], 0.0))
    light = weave.key_light(ctx, v["light"].strip())
    worn = (v["pull"], v["folds"], v["pills"])
    mat = build(
        ctx,
        pile,
        objects,
        color,
        v["thread"],
        holes,
        loose,
        light,
        v["fibre"],
        worn,
        v.get("ripped"),
        v.get("on_skin", False),
    )
    only = {n.strip() for n in v["materials"].replace("，", ",").split(",") if n.strip()}
    mat[MARK], old_ones = True, set()
    for obj in objects:
        wet.settle(ctx, obj, True, sky=False)
        weave.measure(obj, any(k == KNIT for k, _ in pile))
        if not obj.material_slots:
            obj.data.materials.append(None)
        for slot in obj.material_slots:
            old = slot.material
            if only and (not old or old.name not in only):
                continue
            if old and MARK in old:
                old_ones.add(old)
                old = old.get(OLD)
            if old and OLD not in mat:
                mat[OLD] = old
            slot.material = mat
    for old in old_ones:
        if not old.users:
            bpy.data.materials.remove(old)
    said = " > ".join(f"{k}({'|'.join(n)})" if k else n[0] for k, n in pile)
    return Result(True, f"{mat.name}：{said}{real_size.note(ctx, objects)}", {"material": mat.name})


REGISTRY.add(
    Operation(
        id="lookdev.layers",
        label="复合材质",
        description="把几种材质板叠起来、拼起来：清漆盖在漆上，漆下面是铁；经线和纬线织成布；丝袜盖着皮肤，还能撕破。"
        "上面一层挡掉多少光，下面就少多少。汗水、雨水、薄膜还能再接在后面",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只换这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "现成的一种", default="棉布", choices=tuple(PILES)),
            Param(
                "layers",
                "str",
                "自己叠，从上到下用 > 隔开，如 清漆 > 斑驳(油漆|锈) > 铁。"
                f"板：{'、'.join(SLABS)}；拼法：{'、'.join(SHARES)}",
                default="",
            ),
            Param("color", "str", "最上面那种板的颜色 #RRGGBB", default=""),
            Param(
                "thread",
                "float",
                "一根线到下一根多宽，毫米；0 按布料自己的",
                default=0.0,
                min=0.0,
                max=1000.0,
            ),
            Param(
                "gap",
                "float",
                "线和线之间留多大的缝，占一根线的几成；0 按布料自己的",
                default=0.0,
                min=0.0,
                max=0.9,
            ),
            Param(
                "pull", "float", "针织布拉开的地方变透、挤紧的地方变厚，几分", default=1.0, min=0.0, max=3.0
            ),
            Param("folds", "float", "针织布挤紧的地方起褶，几分", default=1.0, min=0.0, max=5.0),
            Param("pills", "float", "起球，几分，0 是新的", default=0.0, min=0.0, max=1.0),
            Param("fibre", "float", "线里的细纤维和粗细不匀", default=1.0, min=0.0, max=3.0),
            Param("light", "str", "线的影子跟着哪盏灯；留空为太阳灯或最亮的灯", default=""),
            Param("torn", "int", "撕几个洞，只撕最上面一层", default=0, min=0, max=12),
            Param("hole", "float", "洞有多大，毫米", default=35.0, min=0.1, max=10000.0),
            Param("at", "str", "洞撕在哪：空物体的名字，逗号分隔；留空为随便挑", default=""),
            Param("seed", "int", "换一种挑法", default=1, min=0, max=100000),
            Param("remove", "bool", "换回原来的材质", default=False),
        ),
        run=_run,
    )
)
