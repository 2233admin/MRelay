# SPDX-License-Identifier: GPL-3.0-only
"""Hologram and glitch: a thing made of light, and a picture of it that jumps.

The hologram goes between any material and its output and keeps what was painted, as light and shade of one
colour. The glitch is in the shape: slices slip sideways for a frame or two, and what slipped shows a colour
fringe. Both are numbers that can be keyed, so a solid thing can turn into its hologram and back.
"""

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, eye_tears, material_post, real_size, toon_nodes, toon_ops

GROUP, SLIP_GROUP, VERSION = "MRelay 全息", "MRelay 故障错位", 1
MARK = material_post.HOLO
SLIP, NEAR = "mrelay_slip", "mrelay_near"
PRESETS = {  # hologram, glitch, how see-through, lines, flicker, one tone, colour
    "全息": (1.0, 0.25, 0.6, 0.55, 0.25, 1.0, "#3FC8FF"),
    "全息小人": (1.0, 0.1, 0.35, 0.3, 0.12, 0.45, "#7FD8FF"),
    "坏掉的投影": (1.0, 1.0, 0.65, 0.8, 0.8, 1.0, "#54FFC4"),
    "只有故障": (0.0, 0.8, 0.0, 0.0, 0.0, 0.0, "#FFFFFF"),
}


def holo_group():
    group, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Shader", "NodeSocketShader")
    socket(group, "底色", "NodeSocketColor", default=(0.5, 0.5, 0.5, 1))
    socket(group, "颜色", "NodeSocketColor", default=(0.05, 0.6, 1, 1))
    for name in ("窗心", "窗横", "窗竖"):
        socket(group, name, "NodeSocketVector")
    for name, value, high in (
        ("全息", 1.0, 1.0),
        ("隔窗看", 0.0, 1.0),
        ("靠近才有", 0.0, 1.0),
        ("透明", 0.6, 1.0),
        ("扫描线", 0.5, 1.0),
        ("闪", 0.2, 1.0),
        ("单色", 1.0, 1.0),
        ("多亮", 1.0, 100.0),
        ("线距", 0.004, 1e6),
        ("Alpha", 1.0, 1.0),
    ):
        socket(group, name, "NodeSocketFloat", default=value, low=0.0, high=high)
    socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    geo = t.node("ShaderNodeNewGeometry").outputs
    high = t.node("ShaderNodeSeparateXYZ", {0: geo["Position"]}).outputs[2]
    now = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    # Fine lines that creep, a broad bright bar that runs up, and a lamp that is not steady.
    fine = m("FRACT", m("ADD", m("DIVIDE", high, i["线距"]), m("MULTIPLY", now, 0.06)))
    fine = m("MULTIPLY", t.step(fine, 0.0, 0.25), m("SUBTRACT", 1.0, t.step(fine, 0.5, 0.75)))
    lines = m("SUBTRACT", 1.0, m("MULTIPLY", i["扫描线"], m("SUBTRACT", 1.0, fine)))
    bar = m(
        "FRACT", m("SUBTRACT", m("DIVIDE", high, m("MULTIPLY", i["线距"], 90.0)), m("MULTIPLY", now, 0.012))
    )
    bar = m("MULTIPLY", m("POWER", bar, 9.0), 0.9)
    beat = t.node("ShaderNodeTexWhiteNoise", {"W": m("FLOOR", m("DIVIDE", now, 2.0))}, noise_dimensions="1D")
    lamp = m("SUBTRACT", 1.0, m("MULTIPLY", i["闪"], m("POWER", beat.outputs["Value"], 2.0)))

    look = m("ABSOLUTE", vec("DOT_PRODUCT", geo["Normal"], geo["Incoming"]))
    rim = m("POWER", m("SUBTRACT", 1.0, m("MINIMUM", look, 1.0)), 2.2)
    grey = t.node("ShaderNodeRGBToBW", {0: i["底色"]}).outputs[0]
    body = m("MULTIPLY_ADD", m("SQRT", m("MAXIMUM", grey, 0.0)), 0.6, 0.08)
    # Shaded softly from the front, so that the form is read though no lamp shines on it.
    body = m("MULTIPLY", body, m("MULTIPLY_ADD", look, 0.7, 0.3))
    one = vec("SCALE", i["颜色"], body)
    own = vec("SCALE", vec("MULTIPLY", i["底色"], vec("ADD", vec("SCALE", i["颜色"], 0.6), (0.4,) * 3)), 1.1)
    color = t.either(i["单色"], own, one)
    color = vec("ADD", color, vec("SCALE", i["颜色"], m("MULTIPLY_ADD", rim, 1.8, bar)))
    slip = t.node("ShaderNodeAttribute", attribute_name=SLIP).outputs["Factor"]
    moved = m("MINIMUM", m("ABSOLUTE", slip), 1.0)
    fringe = t.mix(m("GREATER_THAN", slip, 0.0), (0.0, 0.85, 1.0, 1), (1.0, 0.05, 0.3, 1))
    color = vec("ADD", color, vec("SCALE", fringe, m("MULTIPLY", moved, 0.9)))
    strong = m("MULTIPLY", m("MULTIPLY", lines, lamp), i["多亮"])
    light = t.node("ShaderNodeEmission", {0: color, 1: strong}).outputs[0]
    full = m("MULTIPLY", m("SUBTRACT", 1.0, m("MULTIPLY", i["透明"], m("SUBTRACT", 1.0, rim))), lines)
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    holo = t.node("ShaderNodeMixShader", {0: m("MULTIPLY", full, i["Alpha"]), 1: clear, 2: light}).outputs[0]
    # Its rear does not show through its front; only the first face is lit.
    holo = t.node("ShaderNodeMixShader", {0: geo["Backfacing"], 1: holo, 2: clear}).outputs[0]
    # Seen through a pane: does the way to the eye go through it?
    wide, tall = i["窗横"], i["窗竖"]
    out = vec("CROSS_PRODUCT", wide, tall)
    to = vec("SUBTRACT", i["窗心"], geo["Position"])
    slant = vec("DOT_PRODUCT", geo["Incoming"], out)
    off = m(
        "DIVIDE",
        vec("DOT_PRODUCT", to, out),
        m("ADD", slant, m("MULTIPLY", m("LESS_THAN", m("ABSOLUTE", slant), 1e-9), 1e-6)),
    )
    hit = vec("SUBTRACT", vec("SCALE", geo["Incoming"], off), to)
    seen = m("GREATER_THAN", off, 0.0)
    seen = m("MULTIPLY", seen, m("LESS_THAN", off, t.node("ShaderNodeCameraData").outputs["View Distance"]))
    for axis in (wide, tall):
        far = m("DIVIDE", vec("DOT_PRODUCT", hit, axis), m("MAXIMUM", vec("DOT_PRODUCT", axis, axis), 1e-12))
        seen = m("MULTIPLY", seen, m("LESS_THAN", m("ABSOLUTE", far), 1.0))
    seen = m("MULTIPLY", seen, t.node("ShaderNodeLightPath").outputs["Is Camera Ray"])
    close = t.node("ShaderNodeAttribute", attribute_name=NEAR).outputs["Factor"]
    much = m("MULTIPLY", i["全息"], t.node("ShaderNodeMix", {0: i["隔窗看"], 2: 1.0, 3: seen}).outputs[0])
    much = m("MULTIPLY", much, t.node("ShaderNodeMix", {0: i["靠近才有"], 2: 1.0, 3: close}).outputs[0])
    sound = t.node("ShaderNodeEmission", {0: fringe, 1: m("MULTIPLY", moved, 0.55)}).outputs[0]
    sound = t.node("ShaderNodeAddShader", {0: i["Shader"], 1: sound}).outputs[0]
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: much, 1: sound, 2: holo}).outputs[0]})
    return group


def slip_group():
    group, new = toon_nodes._group(SLIP_GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Geometry", "NodeSocketGeometry")
    socket(group, "故障", "NodeSocketFloat", default=0.3, low=0.0, high=1.0)
    for name in ("错开", "片高"):
        socket(group, name, "NodeSocketFloat", default=0.05, low=0.0, high=1e6)
    socket(group, "靠近", "NodeSocketObject")
    socket(group, "范围", "NodeSocketFloat", default=0.0, low=0.0, high=1e6)
    socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m = t.node("NodeGroupInput").outputs, t.math
    own = t.node("GeometryNodeObjectInfo", {0: t.node("GeometryNodeSelfObject").outputs[0]}).outputs[
        "Transform"
    ]
    back = t.node("FunctionNodeInvertMatrix", {0: own}).outputs[0]
    place = t.node("GeometryNodeInputPosition").outputs[0]
    high = t.node(
        "ShaderNodeSeparateXYZ", {0: t.node("FunctionNodeTransformPoint", {0: place, 1: own}).outputs[0]}
    )
    high = high.outputs[2]
    # Near what disturbs it, if there is such a thing.
    there = t.node("GeometryNodeObjectInfo", {0: i["靠近"]}, transform_space="RELATIVE").outputs["Location"]
    gap = t.vec("LENGTH", t.vec("SUBTRACT", place, there))
    close = m("SUBTRACT", 1.0, t.step(gap, m("MULTIPLY", i["范围"], 0.45), m("MAXIMUM", i["范围"], 1e-9)))
    close = m("MAXIMUM", close, m("LESS_THAN", i["范围"], 1e-8))
    broken = m("MULTIPLY", i["故障"], close)
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]

    def luck(a, b, seed):
        at = t.node("ShaderNodeCombineXYZ", {0: a, 1: b, 2: seed}).outputs[0]
        return t.node("ShaderNodeTexWhiteNoise", {0: at}).outputs["Value"]

    # Thick slices that hold for three frames and thin ones for one; most of the time nothing happens.
    slips = []
    for tall, held, seed, share, far in ((1.0, 3.0, 1.0, 0.5, 1.0), (0.22, 1.0, 5.0, 0.3, 1.6)):
        beat = m("FLOOR", m("DIVIDE", frame, held))
        start = m("MULTIPLY", luck(beat, 0.0, seed), 7.0)
        band = m(
            "FLOOR", m("ADD", m("DIVIDE", high, m("MAXIMUM", m("MULTIPLY", i["片高"], tall), 1e-9)), start)
        )
        now = m("LESS_THAN", luck(beat, 3.0, seed), m("MULTIPLY_ADD", i["故障"], 0.75, 0.25))
        hit = m("LESS_THAN", luck(band, beat, seed + 1), m("MULTIPLY", broken, share))
        way = m("MULTIPLY_ADD", luck(band, beat, seed + 2), 2.0, -1.0)
        slips.append(
            m(
                "MULTIPLY",
                m("MULTIPLY", way, far),
                m("MULTIPLY", hit, m("MULTIPLY", now, m("GREATER_THAN", i["故障"], 0.0))),
            )
        )
    slip = m("ADD", *slips)
    aside = t.node("ShaderNodeCombineXYZ", {0: m("MULTIPLY", slip, i["错开"])}).outputs[0]
    aside = t.node("FunctionNodeTransformDirection", {0: aside, 1: back}).outputs[0]
    # A face with one foot in the next slice would be drawn out into a shelf: it is torn instead.
    corners = t.node("GeometryNodeFieldOnDomain", {0: slip}, domain="POINT", data_type="FLOAT").outputs[0]
    torn = m("GREATER_THAN", m("ABSOLUTE", m("SUBTRACT", corners, slip)), 0.01)  # their mean, and its middle
    made = t.node("GeometryNodeDeleteGeometry", {0: i["Geometry"], 1: torn}, domain="FACE").outputs[0]
    made = t.node("GeometryNodeSetPosition", {"Geometry": made, "Offset": aside}).outputs[0]
    kept = t.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    for key, value in (("Geometry", made), ("Name", SLIP), ("Value", slip)):
        t.put(next(s for s in kept.inputs if s.name == key and s.enabled), value)
    told = t.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    for key, value in (("Geometry", kept.outputs[0]), ("Name", NEAR), ("Value", close)):
        t.put(next(s for s in told.inputs if s.name == key and s.enabled), value)
    t.node("NodeGroupOutput", {0: told.outputs[0]})
    return group


def _pane(node, window):
    """The middle of the pane and its two half sides, as sockets that follow it."""
    t = toon_nodes._Tree(node.id_data)
    box = [max(abs(c[k]) for c in window.bound_box) for k in range(3)]
    thin = box.index(min(box))
    a, b = [k for k in range(3) if k != thin]
    for name, column, half in (("窗心", 3, 1.0), ("窗横", a, box[a]), ("窗竖", b, box[b])):
        aim = t.node("ShaderNodeCombineXYZ")
        for axis in range(3):
            driver = aim.inputs[axis].driver_add("default_value").driver
            driver.type = "SCRIPTED"
            var = driver.variables.new()
            var.name, var.targets[0].id = "v", window
            var.targets[0].data_path = f"matrix_world[{column}][{axis}]"
            driver.expression = f"v * {half}"
        t.put(node.inputs[name], aim.outputs[0])


def screen():
    """The pane itself: nearly clear, with a grid of fine lines, brighter towards its frame."""
    mat = bpy.data.materials.new("全息屏")
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    m, at = t.math, t.node("ShaderNodeTexCoord").outputs["Generated"]
    axes, lines, edge = t.node("ShaderNodeSeparateXYZ", {0: at}).outputs, 0.0, 0.0
    for axis, many in ((axes[0], 24.0), (axes[1], 24.0), (axes[2], 24.0)):
        far = m("ABSOLUTE", m("SUBTRACT", m("FRACT", m("MULTIPLY", axis, many)), 0.5))
        inner = m("ABSOLUTE", m("MULTIPLY_ADD", axis, 2.0, -1.0))
        # The thin axis of the pane has neither lines nor rim: all of it lies at one place.
        flat = m("LESS_THAN", inner, 0.9999)
        lines = m("MAXIMUM", lines, m("MULTIPLY", flat, m("GREATER_THAN", far, 0.475)))
        edge = m("MAXIMUM", edge, m("MULTIPLY", flat, m("POWER", inner, 14.0)))
    strong = m("ADD", m("MULTIPLY_ADD", lines, 0.1, 0.025), m("MULTIPLY", edge, 0.8))
    glow = t.node("ShaderNodeEmission", {0: (0.12, 0.55, 1.0, 1), 1: strong}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeAddShader", {0: clear, 1: glow}).outputs[0]})
    mat.surface_render_method = "BLENDED"
    return mat


def _off(objects, mats):
    done = 0
    for mat in mats:
        with material_post.lifted(mat):
            done += behind.strip(mat, MARK)
        behind.together(objects, mat)
    behind.shared_ink(objects, MARK)
    for obj in objects:
        for mod in [
            k
            for k in obj.modifiers
            if k.type == "NODES" and k.node_group and k.node_group.name.startswith(SLIP_GROUP)
        ]:
            obj.modifiers.remove(mod)
    return done


def _run(ctx, v):
    ctx.view_layer.update()
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = _off(objects, mats)
        return Result(True, f"{done} 个材质去掉了全息", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质，全息没东西可接")
    window, near = (bpy.data.objects.get(v[k]) if v[k] else None for k in ("window", "near"))
    for name, found in ((v["window"], window), (v["near"], near)):
        if name and found is None:
            raise ValueError(f"没有这个物体：{name}")
    if window and window.type != "MESH":
        raise ValueError(f"{window.name} 不是网格，当不了屏幕")
    _off(objects, mats)
    holo, slip, clear, lines, flicker, one, color = PRESETS[v["preset"]]
    mm = real_size.mm(ctx, 1.0)
    how = {
        "颜色": eye_tears._linear(v["color"] or color),
        "全息": holo * v["amount"],
        "透明": clear,
        "扫描线": lines,
        "闪": flicker,
        "单色": one,
        "多亮": v["glow"],
        "线距": v["line"] * mm,
        "隔窗看": float(window is not None),
        "靠近才有": float(near is not None),
    }
    if window and not window.data.materials:
        window.data.materials.append(screen())
    for mat in mats:
        mat = behind.apart(objects, mat, toon_ops._materials)
        paint = behind.painted(mat.node_tree)[0]
        for node in behind.lay(
            mat, MARK, holo_group(), v["preset"], how | ({} if paint is None else {"底色": paint})
        ):
            if window:
                _pane(node, window)
    for ink in behind.own_ink(objects, MARK):  # light has no outline
        for node in behind.lay(ink, MARK, holo_group(), v["preset"], how | {"Alpha": 0.0}):
            if window:
                _pane(node, window)
    slip = slip if v["glitch"] < 0 else v["glitch"]
    for obj in objects:
        mod = obj.modifiers.new("故障错位", "NODES")
        mod.node_group = slip_group()
        for item in mod.node_group.interface.items_tree:
            given = {
                "故障": slip,
                "错开": v["shift"] * mm,
                "片高": v["slice"] * mm,
                "靠近": near,
                "范围": v["reach"] * mm if near else 0.0,
            }.get(item.name)
            if given is not None:
                getattr(mod.properties.inputs, item.identifier).value = given
        obj.update_tag()
    ctx.view_layer.update()
    return Result(
        True,
        f"{len(mats)} 个材质有了{v['preset']}{real_size.note(ctx, objects)}",
        {"materials": [m.name for m in mats]},
    )


REGISTRY.add(
    Operation(
        id="lookdev.hologram",
        label="全息、故障",
        description="全息投影：透明、边上亮、有扫描线，原来画的花纹还在；故障：一片片横着错开，带彩边。"
        "接在任何材质后面，不改原材质。材质节点的“全息”和修改器的“故障”都能打关键帧",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "哪种", default="全息", choices=tuple(PRESETS)),
            Param("amount", "float", "几分全息，0 还是实物", default=1.0, min=0.0, max=1.0),
            Param("glitch", "float", "故障多厉害；-1 为跟着 preset", default=-1.0, min=-1.0, max=1.0),
            Param("shift", "float", "一片最多错开多远，毫米", default=45.0, min=0.0, max=100000.0),
            Param("slice", "float", "一片多高，毫米", default=70.0, min=0.01, max=100000.0),
            Param("line", "float", "扫描线隔多远，毫米", default=7.0, min=0.01, max=100000.0),
            Param("color", "str", "颜色 #RRGGBB；留空为跟着 preset", default=""),
            Param("glow", "float", "多亮", default=1.0, min=0.0, max=100.0),
            Param("window", "str", "只有隔着这块板看到的部分变全息；留空为整个", default=""),
            Param("near", "str", "只有靠近这个物体的部分出故障、变全息；留空为整个", default=""),
            Param("reach", "float", "多近算靠近，毫米", default=300.0, min=0.1, max=100000.0),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
