# SPDX-License-Identifier: GPL-3.0-only
"""What thick stuff is made of: how milky, how clear, how much whey has parted from it.

Yogurt is not white paint. It is curd in whey: where it lies thick it is white, where it is thin one sees
through it, and where the whey has parted the edge is a clear, faintly green-yellow water. So how much gets
through is reckoned from how deep the stuff lies at each place, which the nodes that make its body measure.
All of it is dials on one node, to be turned in the shader editor as well.
"""

from . import eye_tears, real_size, slab, toon_nodes

GROUP, VERSION, DEEP, FLOW = "MRelay 稠料", 2, "mrelay_deep", "mrelay_flow"
# Colour; what one mm of its clear part lets through; how cloudy, how much whey, how grainy, how rough.
KINDS = {
    "酸奶": ((0.87, 0.835, 0.745), (0.985, 0.985, 0.93), 0.6, 0.55, 0.6, 0.24),
    "希腊酸奶": ((0.88, 0.85, 0.77), (0.985, 0.985, 0.93), 0.85, 0.2, 0.9, 0.36),
    "稀酸奶": ((0.86, 0.835, 0.755), (0.98, 0.985, 0.92), 0.5, 0.6, 0.15, 0.1),
    "蜂蜜": ((0.62, 0.2, 0.008), (0.97, 0.78, 0.26), 0.12, 0.0, 0.0, 0.05),
    "粘液": ((0.16, 0.5, 0.05), (0.8, 0.96, 0.55), 0.2, 0.0, 0.0, 0.05),
    "巧克力酱": ((0.07, 0.022, 0.009), (0.5, 0.2, 0.08), 0.95, 0.0, 0.0, 0.13),
}
WET = {"酸奶": 0.6, "希腊酸奶": 0.4, "稀酸奶": 0.8}  # how much of it a film of whey covers
WHEY = (0.8, 0.83, 0.42)


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    for name, value in (("颜色", (0.93, 0.9, 0.82, 1)), ("透过色", (1, 1, 1, 1)), ("乳清色", (*WHEY, 1))):
        socket(tree, name, "NodeSocketColor", default=value)
    for name, value in (("混浊", 0.7), ("乳清", 0.3), ("颗粒", 0.3), ("粗糙", 0.2), ("水光", 0.5)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1.0)
    socket(tree, "细节", "NodeSocketFloat", default=1.0, low=0.0, high=5.0)
    socket(tree, "毫米", "NodeSocketFloat", default=0.001, low=0.0, high=1e6)
    for name, kind in (("Base Color", "Color"), ("透过色", "Color"), ("厚", "Float"), ("粗糙", "Float")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    socket(tree, "Normal", "NodeSocketVector", "OUTPUT")
    for name, kind in (("膜 Normal", "Vector"), ("膜 盖住", "Float"), ("膜 粗糙", "Float")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    unit = m("MAXIMUM", i["毫米"], 1e-9)
    deep = m("DIVIDE", t.node("ShaderNodeAttribute", attribute_name=DEEP).outputs["Factor"], unit)
    deep = m("ADD", deep, m("MULTIPLY", m("LESS_THAN", deep, 1e-6), 10.0))  # not measured: as if deep
    at = vec("SCALE", t.node("ShaderNodeNewGeometry").outputs["Position"], m("DIVIDE", 1.0, unit))
    wisp = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.14, "Detail": 5.0, "Distortion": 1.6})
    wisp = m("SUBTRACT", wisp.outputs["Factor"], 0.5)
    # Curd holds where the stuff lies deep. The whey leaves it at the thin rim, in wisps.
    line = m("MULTIPLY", i["乳清"], 4.5)
    curd = t.step(m("MULTIPLY_ADD", wisp, m("MULTIPLY", line, 2.4), deep), m("MULTIPLY", line, 0.35), line)
    curd = m("MAXIMUM", curd, m("LESS_THAN", i["乳清"], 1e-4))
    # How much one mm stops: nearly nothing when clear, all of it when it is as thick as paste.
    stop = m(
        "MULTIPLY", 0.015, m("POWER", 500.0, m("MULTIPLY", i["混浊"], m("MULTIPLY_ADD", curd, 0.8, 0.2)))
    )
    stop = m("MULTIPLY", stop, m("MULTIPLY_ADD", wisp, 1.2, 1.0))
    own = t.node("ShaderNodeSeparateColor", {0: i["透过色"]}).outputs
    parts = {}
    for k, blue in enumerate((1.0, 1.12, 1.35)):  # small drops of fat throw blue back sooner
        parts[k] = m("MULTIPLY", own[k], m("EXPONENT", m("MULTIPLY", stop, -blue)))
    clear = t.node("ShaderNodeCombineColor", parts).outputs[0]
    color = t.mix(curd, i["乳清色"], i["颜色"])
    fine = i["细节"]

    def noise(place, size, detail=2.0, warp=0.0):
        given = {"Vector": place, "Scale": 1 / size, "Detail": detail, "Distortion": warp}
        return t.node("ShaderNodeTexNoise", given).outputs["Factor"]

    # Large: lumps of curd under the skin, and lines drawn out along the way it ran.
    soft = m("MULTIPLY", noise(at, 4.5, 1.0), 0.6)
    lumps = m("MULTIPLY", t.step(noise(at, 1.1, 2.0), 0.35, 0.8), 0.14)
    own_way = t.node("ShaderNodeAttribute", attribute_name=FLOW).outputs["Vector"]
    across, run, drawn = t.node("ShaderNodeSeparateXYZ", {0: own_way}).outputs
    across, run = m("DIVIDE", across, unit), m("DIVIDE", run, unit)
    line_at = t.node("ShaderNodeCombineXYZ", {0: across, 1: m("MULTIPLY", run, 0.055), 2: 3.7}).outputs[0]
    ridge = m(
        "ADD", m("MULTIPLY", noise(line_at, 0.8, 3.0), 0.2), m("MULTIPLY", noise(line_at, 0.3, 2.0), 0.06)
    )
    ridge = m("MULTIPLY", m("MULTIPLY", ridge, drawn), fine)
    # Small: the grain of the curd, some tenths of a mm, and pinholes where air got out.
    grit = m("ADD", m("MULTIPLY", noise(at, 0.42, 3.0), 0.05), m("MULTIPLY", noise(at, 0.16, 2.0), 0.02))
    holes = 0.0
    for size, many in ((2.6, 0.2), (1.1, 0.1)):
        cell = t.node("ShaderNodeTexVoronoi", {"Vector": at, "Scale": 1 / size}).outputs
        luck = t.node("ShaderNodeSeparateColor", {0: cell["Color"]}).outputs
        far = m("DIVIDE", cell["Distance"], m("MULTIPLY_ADD", luck[1], 0.1, 0.07))
        pit = m(
            "SUBTRACT",
            m("MULTIPLY", t.step(far, 1.0, 0.45), 0.13),
            m("MULTIPLY", t.step(far, 1.6, 1.05), 0.03),
        )
        holes = m("MULTIPLY_ADD", m("MULTIPLY", pit, size / 2), m("LESS_THAN", luck[0], many), holes)
    grit = m("MULTIPLY", m("SUBTRACT", grit, holes), fine)
    broad = m("MULTIPLY", m("ADD", soft, lumps), i["颗粒"])
    broad = m("ADD", broad, m("MULTIPLY", ridge, 0.7))
    high = m(
        "MULTIPLY",
        m("MULTIPLY", m("ADD", broad, m("MULTIPLY", grit, m("MULTIPLY_ADD", i["颗粒"], 2.0, 0.4))), curd),
        unit,
    )
    bump = t.node("ShaderNodeBump", {"Height": high, "Distance": 1.0}).outputs[0]
    # Whey stands on it as a film: it fills the grain, so it is smooth, and it has drawn back in places.
    pool = t.step(noise(at, 7.0, 4.0, 0.8), m("SUBTRACT", 0.72, m("MULTIPLY", i["水光"], 0.6)), 0.75)
    pool = m("MAXIMUM", pool, m("SUBTRACT", 1.0, curd))
    pool = m("MULTIPLY", pool, m("MINIMUM", m("MULTIPLY", i["水光"], 4.0), 1.0))
    low = m("MULTIPLY", m("MULTIPLY", broad, curd), m("MULTIPLY", unit, 0.6))
    skin = t.node("ShaderNodeBump", {"Height": low, "Distance": 1.0}).outputs[0]
    film_rough = m("MULTIPLY_ADD", noise(at, 1.6, 3.0), 0.14, 0.01)
    # Dry curd is duller, and each grain differs a little.
    rough = m("MULTIPLY", i["粗糙"], m("MULTIPLY_ADD", noise(at, 0.7, 2.0), 0.9, 0.85))
    rough = m("MULTIPLY", rough, m("MULTIPLY_ADD", curd, 0.75, 0.25))
    tint = m("MULTIPLY_ADD", m("SUBTRACT", m("ADD", grit, m("MULTIPLY", wisp, 0.12)), 0.03), 0.7, 1.0)
    color = vec("SCALE", color, m("MINIMUM", tint, 1.04))
    out = {0: color, 1: clear, 2: deep, 3: rough, 4: bump, 5: skin, 6: pool, 7: film_rough}
    t.node("NodeGroupOutput", out)
    return tree


def material(ctx, kind, color="", cloudy=-1.0, whey=-1.0, grain=-1.0, rough=-1.0, wet=-1.0, detail=1.0):
    """The stuff; what is below nought or empty stays as this kind has it."""
    own_color, through, *own = KINDS[kind]
    cloudy, whey, grain, rough = (
        a if a >= 0 else b for a, b in zip((cloudy, whey, grain, rough), own, strict=True)
    )
    base = next(n for n in (kind, "酸奶") if n in slab.SLABS)
    mat = slab.build(ctx, [(None, ["水膜"]), (None, [base])], [])
    sheets = {n.label: n for n in mat.node_tree.nodes if n.type == "GROUP"}
    mat.name = kind
    t = toon_nodes._Tree(mat.node_tree)
    given = {"颜色": eye_tears._linear(color) if color.strip() else (*own_color, 1), "透过色": (*through, 1)}
    given |= {"混浊": cloudy, "乳清": whey, "颗粒": grain, "粗糙": rough, "毫米": real_size.mm(ctx, 1.0)}
    given |= {"水光": wet if wet >= 0 else WET.get(kind, 0.0), "细节": detail}
    dials = t.node("ShaderNodeGroup", given, node_tree=group())
    dials.label, dials.location = f"{kind}：在这里调", (-300, 0)
    sheet, film = sheets[base], sheets["水膜"]
    for out in dials.outputs:
        name = out.name.removeprefix("膜 ")
        t.put((sheet if name == out.name else film).inputs[name], out)
    sheet.inputs["散射深"].default_value = (7.0 - 4.0 * cloudy) * real_size.mm(ctx, 1.0)
    # Light goes on spreading in it: a blended surface could not do that in Eevee.
    mat.surface_render_method, mat.use_transparent_shadow = "DITHERED", True
    return mat


def params(Param):
    return (
        Param("color", "str", "颜色 #RRGGBB；留空按它自己的", default=""),
        Param(
            "cloudy", "float", "混浊几分：0 清的，1 一点不透；-1 按它自己的", default=-1.0, min=-1.0, max=1.0
        ),
        Param("whey", "float", "边上析出多少乳清，0 到 1；-1 按它自己的", default=-1.0, min=-1.0, max=1.0),
        Param("grain", "float", "细小的奶块，0 到 1；-1 按它自己的", default=-1.0, min=-1.0, max=1.0),
        Param("rough", "float", "多哑光，0 到 1；-1 按它自己的", default=-1.0, min=-1.0, max=1.0),
        Param("wet", "float", "表面浮着多少水光，0 到 1；-1 按它自己的", default=-1.0, min=-1.0, max=1.0),
        Param("detail", "float", "细纹、奶粒、针眼气泡，几分", default=1.0, min=0.0, max=5.0),
    )


def of(ctx, kind, v):
    return material(
        ctx, kind, *(v[k] for k in ("color", "cloudy", "whey", "grain", "rough", "wet", "detail"))
    )


def measured(t, body, below):
    """The body with how deep it lies over the thing below, stored for the material."""
    near = t.node("GeometryNodeProximity", {0: below}, target_element="FACES").outputs["Distance"]
    given = {"Geometry": body, "Name": DEEP, "Value": t.math("MAXIMUM", near, 1e-7)}
    return t.node("GeometryNodeStoreNamedAttribute", given).outputs[0]


def streaked(t, body, grains):
    """Writes on the body where each place is on its strand: round it, along it, and whether it is on one."""
    m, vec = t.math, t.vec
    place = t.node("GeometryNodeInputPosition").outputs[0]
    near = t.node("GeometryNodeSampleNearest", {"Geometry": grains}, domain="POINT").outputs[0]

    def of(value, kind="FLOAT_VECTOR"):
        node = t.node("GeometryNodeSampleIndex", data_type=kind, domain="POINT")
        for key, what in {"Geometry": grains, "Value": value, "Index": near}.items():
            t.put(next(s for s in node.inputs if s.name == key and s.enabled), what)
        return next(s for s in node.outputs if s.enabled)

    def own(name, kind="FLOAT_VECTOR"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    flow, out, middle = of(own("flow")), of(own("out")), of(place)
    off = vec("SUBTRACT", place, middle)
    side = vec("NORMALIZE", vec("CROSS_PRODUCT", flow, out))
    out = vec("CROSS_PRODUCT", side, flow)
    turn = m("ARCTAN2", vec("DOT_PRODUCT", off, side), vec("DOT_PRODUCT", off, out))
    across = m("MULTIPLY", turn, of(t.node("GeometryNodeInputRadius").outputs[0], "FLOAT"))
    run = m("ADD", of(own("run", "FLOAT"), "FLOAT"), vec("DOT_PRODUCT", off, flow))
    drawn = t.node("GeometryNodeBlurAttribute", {"Value": vec("LENGTH", flow), "Iterations": 5}).outputs[0]
    value = t.node("ShaderNodeCombineXYZ", {0: across, 1: run, 2: drawn}).outputs[0]
    node = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": body, "Name": FLOW}, data_type="FLOAT_VECTOR"
    )
    t.put(next(s for s in node.inputs if s.name == "Value" and s.enabled), value)
    return node.outputs[0]
