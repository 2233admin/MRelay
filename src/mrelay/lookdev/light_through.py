# SPDX-License-Identifier: GPL-3.0-only
"""Light from behind that comes through cloth, hair and leaves: a node behind any material.

A lamp's shadow says what stands between a point and the lamp. Cloth is made half clear to shadow rays, so
each layer takes some of the light and dyes it, while a body stops it: the near side of a sleeve shows the
arm in it. In EEVEE this is asked of the shadow maps, once per lamp. (Its Raycast node knows only what the
camera sees, not what is in the sleeve.) In Cycles rays are sent. The look, with shadows from inside a tube
of cloth, is after kensyouen_Y; the nodes are our own.
"""

import json
import math
import re

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_tears, material_post, toon_nodes, toon_ops

GROUP, TRACED, LAMP, VERSION = "MRelay 透光", "MRelay 透光 Cycles", "MRelay 透光的灯", 1
CLEAR = "mrelay_lets_light"  # on faces: 1 where light comes through
SETTINGS = material_post.THROUGH  # on the node and on the material
LAYERS = 5
COLOR = re.compile(
    r"(\w+_)?(base ?_?(color|colour|map|tex)?|albedo|diffuse( ?_?(color|map))?|main_?tex)", re.I
)
ALPHA = re.compile(r"alpha", re.I)
FAR, SKIP = 1000.0, 0.0005
DIALS = (  # socket, value, highest
    ("透多少", 0.8, 4.0),
    ("每层剩多少", 0.7, 1.0),
    ("染色", 1.0, 4.0),
    ("影子深浅", 1.0, 1.0),
    ("影子多软", 1.0, 10.0),
    ("斜着看变厚", 0.5, 1.0),
    ("离布多远", 0.01, 10.0),
    ("Alpha", 1.0, 1.0),
)


def lamp_group(lamp):
    """Where the light of this lamp comes from: its place and the way it points, by drivers on the lamp."""
    name = f"{LAMP} {lamp.name}"
    group, new = toon_nodes._group(name, "ShaderNodeTree", VERSION)
    if not new:
        return group
    t = toon_nodes._Tree(group)
    for socket, kind in (("Place", "Vector"), ("Aim", "Vector"), ("Color", "Color"), ("Sun", "Float")):
        toon_nodes._socket(group, socket, f"NodeSocket{kind}", "OUTPUT")
    place, aim = t.node("ShaderNodeCombineXYZ"), t.node("ShaderNodeCombineXYZ")
    color, sun = t.node("ShaderNodeCombineColor"), t.node("ShaderNodeValue")
    sun.outputs[0].default_value = float(lamp.data.type == "SUN")
    given = {"Place": place, "Aim": aim, "Color": color, "Sun": sun}
    t.node("NodeGroupOutput", {k: n.outputs[0] for k, n in given.items()})
    for k in range(3):
        _drive(place.inputs[k], lamp, f"matrix_world[3][{k}]")
        _drive(aim.inputs[k], lamp, f"matrix_world[2][{k}]")
        # A sun of strength pi lights white to white; of other lamps only the colour counts.
        much = f"v * c / {math.pi:.6f}" if lamp.data.type == "SUN" else "c * (v > 0)"
        _drive(color.inputs[k], lamp, "data.energy", much, color=f"data.color[{k}]")
    return group


def _drive(socket, lamp, path, expression="v", color=None):
    driver = socket.driver_add("default_value").driver
    driver.type, driver.expression = "SCRIPTED", expression if color is None else f"0 if h else {expression}"
    for name, data in (("v", path), ("c", color), ("h", "hide_render" if color else None)):
        if data:
            variable = driver.variables.new()
            variable.name, variable.targets[0].id = name, lamp
            variable.targets[0].data_path = data


def _start(name):
    """(tree, what it is given, how squarely light falls on the far side)"""
    group, new = toon_nodes._group(name, "ShaderNodeTree", VERSION)
    if not new:
        return group, None, None
    socket = toon_nodes._socket
    socket(group, "Shader", "NodeSocketShader")
    socket(group, "底色", "NodeSocketColor", default=(0.8, 0.8, 0.8, 1))
    socket(group, "透出的颜色", "NodeSocketColor", default=(1, 1, 1, 1))
    for key, value, high in DIALS:
        socket(group, key, "NodeSocketFloat", default=value, low=0.0, high=high)
    if name == TRACED:
        for key, kind in (("Place", "Vector"), ("Aim", "Vector"), ("Color", "Color"), ("Sun", "Float")):
            socket(group, key, f"NodeSocket{kind}")
    socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(group)
    return group, t, t.node("NodeGroupInput").outputs


def _own(t):
    """1 on faces that let light through: a material may be on others as well."""
    return t.node("ShaderNodeAttribute", attribute_name=CLEAR).outputs["Factor"]


def _falls(t, i, toward):
    """(whether the lamp is on the far side of the cloth, how much longer the way through it is)"""
    # Normals look at the viewer on both sides, so this is about the side that is seen.
    normal = t.node("ShaderNodeNewGeometry").outputs["Normal"]
    slope = t.math("MULTIPLY", t.vec("DOT_PRODUCT", normal, toward), -1.0)
    slant = t.math("SUBTRACT", t.math("DIVIDE", 1.0, t.math("MAXIMUM", slope, 0.25)), 1.0)
    return t.math("MULTIPLY", t.step(slope, 0.0, 0.12), _own(t)), t.math(
        "MULTIPLY_ADD", slant, i["斜着看变厚"], 1.0
    )


def _dyed(t, i, thick):
    """The colour of light that came through so much cloth."""
    color = t.node("ShaderNodeGamma", {0: i["底色"], 1: t.math("MULTIPLY", thick, i["染色"])}).outputs[0]
    left = t.math("POWER", i["每层剩多少"], t.math("SUBTRACT", thick, 1.0))
    return t.vec("SCALE", t.vec("MULTIPLY", color, i["透出的颜色"]), left)


def _seen(t, i, arrives):
    """The light at the far side, with the shadows in it as deep as asked."""
    return t.vec("ADD", t.vec("SCALE", arrives, i["影子深浅"]), t.math("SUBTRACT", 1.0, i["影子深浅"]))


def _end(t, i, glow):
    """The glow on top of the material. To the shadow of a lamp the cloth is a filter, not a wall."""
    seen = t.node("ShaderNodeAddShader", {0: i["Shader"], 1: glow}).outputs[0]
    dye = t.node("ShaderNodeGamma", {0: i["底色"], 1: i["染色"]}).outputs[0]
    dye = t.vec("SCALE", t.vec("SCALE", dye, i["每层剩多少"]), _own(t))
    filtered = t.mix(i["Alpha"], (1, 1, 1, 1), dye)
    clear = t.node("ShaderNodeBsdfTransparent", {0: filtered}).outputs[0]
    shadow = t.node("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: shadow, 1: seen, 2: clear}).outputs[0]})


def drawn_group():
    """For EEVEE: every lamp, by its shadow map."""
    group, t, i = _start(GROUP)
    if t is None:
        return group
    m, vec = t.math, t.vec
    toward = t.node("ShaderNodeLightEvaluation").outputs["Direction"]
    strength = t.node("ShaderNodeLightEvaluation", {"Normal": toward}).outputs["Factor"]
    lamp = t.node("ShaderNodeLightInfo").outputs
    strength = m("MINIMUM", m("MULTIPLY", strength, lamp["Power"]), 4.0)
    behind, thick = _falls(t, i, toward)
    # From a little behind the cloth: its own layer is counted by the dye, and a shadow map is not that fine.
    start = vec(
        "ADD", t.node("ShaderNodeNewGeometry").outputs["Position"], vec("SCALE", toward, i["离布多远"])
    )
    arrives = t.node("ShaderNodeShadowRaycast", {"Position": start, "Softness": i["影子多软"]}).outputs[0]
    light = vec("MULTIPLY", vec("MULTIPLY", _dyed(t, i, thick), _seen(t, i, arrives)), lamp["Color"])
    much = m("MULTIPLY", m("MULTIPLY", strength, behind), m("MULTIPLY", i["透多少"], i["Alpha"]))
    given = {"Diffuse Light": vec("SCALE", light, much), "Diffuse Color": (1, 1, 1, 1)}
    _end(t, i, t.node("ShaderNodeLightAccumulation", given).outputs[0])
    return group


def traced_group():
    """For Cycles, which has no nodes that run once per lamp: one lamp, by rays."""
    group, t, i = _start(TRACED)
    if t is None:
        return group
    m, vec = t.math, t.vec
    here = t.node("ShaderNodeNewGeometry").outputs["Position"]
    away = vec("SUBTRACT", i["Place"], here)
    toward = t.mix(i["Sun"], vec("NORMALIZE", away), vec("NORMALIZE", i["Aim"]))
    left = t.node("ShaderNodeMix", {0: i["Sun"], 2: vec("LENGTH", away), 3: FAR}).outputs[0]
    behind, thick = _falls(t, i, toward)
    # A lamp has a size: each sample goes to another point of it, so a shadow is soft where it falls far.
    noise = t.node("ShaderNodeTexWhiteNoise", {"Vector": vec("SCALE", here, 7919.0)}).outputs["Color"]
    shake = vec("SCALE", vec("SUBTRACT", noise, (0.5, 0.5, 0.5)), m("MULTIPLY", i["影子多软"], 0.05))
    aim = vec("NORMALIZE", vec("ADD", toward, shake))
    skip = vec("SCALE", aim, SKIP)
    start, going, blocked = vec("ADD", here, vec("SCALE", aim, i["离布多远"])), 1.0, 0.0
    marks = (CLEAR, toon_nodes.HULL_ATTR, toon_nodes.THROUGH_ATTR)
    for _ in range(LAYERS):
        ray = t.node("ShaderNodeRaycast", {"Position": start, "Direction": aim, "Length": left})
        for name in marks:
            ray.sample_attribute_items.new("FLOAT", name)
            ray.inputs[name].default_value = name
        hit = m("MULTIPLY", ray.outputs["Is Hit"], going)
        cloth = m("GREATER_THAN", ray.outputs[CLEAR], 0.5)
        ghost = m("GREATER_THAN", m("MAXIMUM", ray.outputs[marks[1]], ray.outputs[marks[2]]), 0.5)
        going = m("MULTIPLY", hit, m("MAXIMUM", cloth, ghost))
        blocked = m("MAXIMUM", blocked, m("SUBTRACT", hit, going))
        thick = m("ADD", thick, m("MULTIPLY", hit, m("MULTIPLY", cloth, m("SUBTRACT", 1.0, ghost))))
        start = vec("ADD", ray.outputs["Hit Position"], skip)
        left = m("MAXIMUM", m("SUBTRACT", left, ray.outputs["Hit Distance"]), 0.0)
    light = m("SUBTRACT", 1.0, m("MULTIPLY", blocked, i["影子深浅"]))
    much = m("MULTIPLY", m("MULTIPLY", light, behind), m("MULTIPLY", i["透多少"], i["Alpha"]))
    color = vec("MULTIPLY", _dyed(t, i, thick), i["Color"])
    _end(t, i, t.node("ShaderNodeEmission", {0: color, 1: much}).outputs[0])
    return group


def mark(obj, names):
    """Writes on the faces which of them let light through."""
    mesh = obj.data
    slots = [bool(m and m.name in names) for m in toon_ops._materials(obj)] or [False]
    at = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", at)
    clear = np.array(slots, np.float32)[np.minimum(at, len(slots) - 1)]
    old = mesh.attributes.get(CLEAR)
    if old:
        mesh.attributes.remove(old)
    if clear.any():
        mesh.attributes.new(CLEAR, "FLOAT", "FACE").data.foreach_set("value", clear)


def strip(mat):
    """The material as it was; whether there was anything to take off."""
    if mat.node_tree is None or SETTINGS not in mat:
        return False
    tree, kept = mat.node_tree, json.loads(mat[SETTINGS])
    for node in [n for n in tree.nodes if n.get(SETTINGS) and n.inputs.get("Shader")]:
        source = next((k.from_socket for k in node.inputs["Shader"].links), None)
        for link in list(node.outputs[0].links):
            target = link.to_socket
            tree.links.remove(link)
            if source:
                tree.links.new(source, target)
    for own in [n for n in tree.nodes if n.get(SETTINGS)]:
        tree.nodes.remove(own)
    mat.use_transparent_shadow = kept["shadow"]
    del mat[SETTINGS]
    return True


def _paint(tree):
    """[what the colour is fed, what the alpha is fed]; for the colour None if no input looks like one."""
    given = []
    for names in (COLOR, ALPHA):
        found = [k for n in tree.nodes for k in n.inputs if names.fullmatch(k.name) and k.type != "SHADER"]
        # What a picture feeds counts for more than a plain colour, and a whole look for more than one BSDF.
        found.sort(key=lambda k: (k.is_linked, k.node.type == "GROUP"), reverse=True)
        if not found:
            given.append(None)
        elif found[0].is_linked:
            given.append(found[0].links[0].from_socket)
        else:
            value = found[0].default_value
            given.append(tuple(value) if hasattr(value, "__len__") else value)
    return given


def lay(mat, lamp, how):
    with material_post.lifted(mat):
        strip(mat)
        tree = mat.node_tree
        out = toon_ops._output(tree)
        if not out.inputs["Surface"].is_linked:
            raise ValueError(f"材质 {mat.name} 的输出上没有接东西")
        t = toon_nodes._Tree(tree)
        color, alpha = _paint(tree)
        lost = color is None
        color, alpha = (0.5, 0.5, 0.5, 1.0) if lost else color, 1.0 if alpha is None else alpha
        traced = tree.get_output_node("CYCLES")
        if traced is None or traced == out:  # Cycles needs a way of its own
            traced = t.node("ShaderNodeOutputMaterial", target="CYCLES")
            traced[SETTINGS] = True
            tree.links.new(out.inputs["Surface"].links[0].from_socket, traced.inputs["Surface"])
            traced.location = out.location.x, out.location.y - 180
        for end, group in ((out, drawn_group()), (traced, traced_group())):
            surface = end.inputs["Surface"]
            if not surface.is_linked:
                continue
            given = {"Shader": surface.links[0].from_socket, "底色": color, "Alpha": alpha} | how
            if end == traced:
                light = t.node("ShaderNodeGroup", node_tree=lamp_group(lamp))
                light[SETTINGS], light.location = True, (end.location.x - 460, end.location.y)
                given |= {o.name: o for o in light.outputs}
            node = t.node("ShaderNodeGroup", node_tree=group)
            for name, value in given.items():
                t.put(node.inputs[name], value)
            node.label, node[SETTINGS] = "透光", True
            node.location = end.location.x - 220, end.location.y
            tree.links.new(node.outputs[0], surface)
        mat[SETTINGS] = json.dumps({"shadow": mat.use_transparent_shadow})
        mat.use_transparent_shadow = True
    return lost


def _lamp(ctx, name):
    lamps = [o for o in ctx.scene.objects if o.type == "LIGHT" and not o.hide_render]
    if name:
        found = next((o for o in lamps if o.name == name), None)
        if found is None:
            raise ValueError(f"没有叫 {name} 的灯；现有：{'、'.join(o.name for o in lamps) or '无'}")
        return found
    suns = [o for o in lamps if o.data.type == "SUN"]
    if not lamps:
        raise ValueError("场景里没有灯，先放一盏在人物后面")
    return max(suns or lamps, key=lambda o: o.data.energy)


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    only = {n.strip() for n in v["materials"].replace("，", ",").split(",") if n.strip()}
    mats = {m for o in objects for m in toon_ops._materials(o) if m and m.node_tree}
    if missing := only - {m.name for m in mats}:
        there = "、".join(sorted(m.name for m in mats)) or "无"
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(missing))}；现有：{there}")
    mats = sorted((m for m in mats if not only or m.name in only), key=lambda m: m.name)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += strip(mat)
    else:
        if not mats:
            raise ValueError("这些物体上没有材质")
        lamp, lost = _lamp(ctx, v["lamp"]), []
        how = {
            "透出的颜色": eye_tears._linear(v["color"]),
            "透多少": v["amount"],
            "每层剩多少": v["keep"],
            "染色": v["dye"],
            "影子深浅": v["shadow"],
            "影子多软": v["soft"],
            "斜着看变厚": v["folds"],
        }
        for mat in mats:
            sizes = [max(o.dimensions) for o in objects if mat in toon_ops._materials(o)]
            if lay(mat, lamp, how | {"离布多远": 0.008 * max(sizes)}):
                lost.append(mat.name)
    if v["remove"]:  # a material is shared: where it is gone, nothing is left to mark
        objects = [o for o in bpy.data.objects if o.type == "MESH" and not o.data.library]
        objects = [o for o in objects if CLEAR in o.data.attributes]
    for obj in objects:
        mark(obj, {m.name for m in toon_ops._materials(obj) if m and SETTINGS in m})
    if v["remove"]:
        return Result(True, f"{done} 个材质不再透光", {"removed": done})
    return Result(
        True,
        f"{len(mats)} 个材质能透光了" + (f"；{'、'.join(lost)} 没认出底色，按灰色算" if lost else ""),
        {"materials": [m.name for m in mats], "lamp": lamp.name},
    )


REGISTRY.add(
    Operation(
        id="lookdev.light_through",
        label="逆光透光",
        description="灯在后面时，布、头发、叶子透出光来，里面的身体、手臂在布上投出影子；隔几层布就暗几层。"
        "接在任何材质后面，不改原材质，能单独去掉",
        params=(
            Param(
                "objects",
                "str",
                "哪些物体透光，逗号分隔；留空为选中的。同一个材质的别的物体不受影响",
                default="",
            ),
            Param(
                "materials", "str", "哪些材质透光，逗号分隔；留空为全部。皮肤不要写进来，它要挡光", default=""
            ),
            Param("lamp", "str", "Cycles 里算哪盏灯，留空为最亮的太阳灯；实时渲染里每盏灯都算", default=""),
            Param("amount", "float", "透出多少光", default=0.8, min=0.0, max=4.0),
            Param("keep", "float", "多隔一层布还剩多少", default=0.7, min=0.0, max=1.0),
            Param("dye", "float", "光被布染上多少颜色，隔的层数越多越浓", default=1.0, min=0.0, max=4.0),
            Param("shadow", "float", "里面的东西投在布上的影子有多深", default=1.0, min=0.0, max=1.0),
            Param("soft", "float", "影子多软，按灯本身的大小算；0 是硬边", default=1.0, min=0.0, max=10.0),
            Param("folds", "float", "光斜着穿过布时变暗多少，褶皱会显出来", default=0.5, min=0.0, max=1.0),
            Param("color", "str", "再染一层颜色 #RRGGBB", default="#FFFFFF"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
