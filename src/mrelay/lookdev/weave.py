# SPDX-License-Identifier: GPL-3.0-only
"""Woven cloth, thread by thread: which one lies on top, how high, what it hides and what it shades.

After what is known in public of surface models of cloth (Zhu, Jarabo, Aliaga, Yan and Chiang, "A Realistic
Surface-based Cloth Rendering Model", 2023: threads mask and shadow one another, and light comes straight
through between them). The nodes are our own and far simpler: heights are worked out from the weave, looked at
along the view and along the key light.

Everything is counted in threads: one unit is from one thread to the next.
"""

import itertools
import math

import numpy as np

from . import toon_nodes

RELIEF, GROUP, KNIT, VERSION = "MRelay 线高", "MRelay 织法", "MRelay 针织", 2
STEPS = (0.2, 0.45, 0.8, 1.3)  # how far towards the light one looks for a thread in the way
HOW = (("一轮", 2.0), ("经在上", 1.0), ("错开", 1.0), ("线宽", 1.0))


def relief_group():
    """At a place in the weave: is it warp, how high, is it a gap, and where on its thread."""
    group, new = toon_nodes._group(RELIEF, "ShaderNodeTree", VERSION)
    if not new:
        return group
    toon_nodes._socket(group, "哪里", "NodeSocketVector")
    for name, value in HOW:
        toon_nodes._socket(group, name, "NodeSocketFloat", default=value, low=0.0, high=1000.0)
    for name in ("是经线", "高", "缝", "横", "顺"):
        toon_nodes._socket(group, name, "NodeSocketFloat", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m = t.node("NodeGroupInput").outputs, t.math
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: i["哪里"]}).outputs
    turn = m("MULTIPLY_ADD", m("FLOOR", v), i["错开"], m("FLOOR", u))
    warp = m("LESS_THAN", m("FLOORED_MODULO", m("ADD", turn, 0.01), i["一轮"]), i["经在上"])
    a, b = (m("MULTIPLY", m("SUBTRACT", m("FRACT", x), 0.5), 2.0) for x in (u, v))

    def of(which, x, y):
        return t.node("ShaderNodeMix", {0: which, 2: y, 3: x}).outputs[0]

    # The thread on top, if it is wide enough to be here; else the one below it; else nothing.
    top = m("LESS_THAN", m("ABSOLUTE", of(warp, a, b)), i["线宽"])
    seen = m("ABSOLUTE", m("SUBTRACT", warp, m("SUBTRACT", 1.0, top)))
    across, along = of(seen, a, b), of(seen, b, a)
    slim = m("DIVIDE", across, m("MAXIMUM", i["线宽"], 0.01))
    gap = m("GREATER_THAN", m("ABSOLUTE", slim), 1.0)
    round_ = m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", slim, slim)), 0.0))
    # It bends down to its ends where it goes under; the one below lies a thread lower.
    bend = m("MULTIPLY", m("MULTIPLY", along, along), m("DIVIDE", 0.4, i["一轮"]))
    tall = m("SUBTRACT", m("MULTIPLY", round_, m("MULTIPLY", i["线宽"], 0.45)), bend)
    tall = m("SUBTRACT", tall, m("MULTIPLY", m("SUBTRACT", 1.0, top), 0.35))
    tall = m("MULTIPLY_ADD", gap, -0.4, tall)
    t.node("NodeGroupOutput", {0: seen, 1: tall, 2: gap, 3: slim, 4: along})
    return group


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "线多密", "NodeSocketFloat", default=100.0, low=0.0, high=1e6)
    for name, value in (*HOW, ("影子", 0.0), ("纤维", 1.0), ("不匀", 1.0), ("圆", 1.0)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1000.0)
    socket(tree, "朝灯", "NodeSocketVector", default=(0, 0, 1))
    for name, kind in (("是经线", "Float"), ("Normal", "Vector"), ("深浅", "Float"), ("影子", "Float")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    for name, kind in (("缝", "Float"), ("横着线", "Vector")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    geo = t.node("ShaderNodeNewGeometry").outputs
    normal = geo["Normal"]
    # Along the picture's two sides, in the world; a normal map knows which way a mirrored one goes.
    side, up = (
        t.node("ShaderNodeNormalMap", {"Color": c}).outputs[0] for c in ((1, 0.5, 0.5, 1), (0.5, 1, 0.5, 1))
    )

    def flat(direction):
        """(its slant over the cloth as a vector in the picture, how steeply it leaves the cloth)"""
        x, y = vec("DOT_PRODUCT", direction, side), vec("DOT_PRODUCT", direction, up)
        return t.node("ShaderNodeCombineXYZ", {0: x, 1: y}).outputs[0], vec("DOT_PRODUCT", direction, normal)

    def look(place, width):
        how = {"哪里": place, "线宽": width} | {name: i[name] for name, _ in HOW[:3]}
        return t.node("ShaderNodeGroup", how, node_tree=relief_group()).outputs

    place = vec("SCALE", t.node("ShaderNodeTexCoord").outputs["UV"], i["线多密"])
    # No thread is quite straight, and none is equally thick all along.
    drift = t.node("ShaderNodeTexNoise", {"Vector": place, "Scale": 0.12, "Detail": 2.0}).outputs
    sway = vec("SCALE", vec("SUBTRACT", drift["Color"], (0.5, 0.5, 0.5)), m("MULTIPLY", i["不匀"], 0.7))
    place = vec("ADD", place, sway)
    thick = m("MULTIPLY", m("SUBTRACT", drift["Factor"], 0.5), m("MULTIPLY", i["不匀"], 0.35))
    width = m("MINIMUM", m("MULTIPLY", i["线宽"], m("ADD", 1.0, thick)), 1.0)
    width = m("MAXIMUM", width, m("FLOOR", i["线宽"]))  # cloth without gaps gets none

    # Seen at a slant, a higher thread hides what lies behind it.
    slant, steep = flat(geo["Incoming"])
    slant = vec("SCALE", slant, m("DIVIDE", 1.0, m("MAXIMUM", m("ABSOLUTE", steep), 0.35)))
    at = place
    for _ in range(2):
        at = vec("ADD", place, vec("SCALE", slant, look(at, width)["高"]))
    here = look(at, width)

    # Towards the light: is a thread higher than the ray that leaves from here?
    slant, steep = flat(i["朝灯"])
    long = m("MAXIMUM", vec("LENGTH", slant), 1e-4)
    ahead, rise = vec("SCALE", slant, m("DIVIDE", 1.0, long)), m("DIVIDE", m("MAXIMUM", steep, 0.0), long)
    dark = 0.0
    for far in STEPS:
        there = look(vec("ADD", at, vec("SCALE", ahead, far)), width)["高"]
        over = m("SUBTRACT", there, m("MULTIPLY_ADD", rise, far, here["高"]))
        dark = m("MAXIMUM", dark, t.step(over, 0.02, 0.16))
    dark = m("MULTIPLY", dark, i["影子"])

    # Fibres: a thread is twisted, so they run round it at a slant, and catch light one by one.
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: at}).outputs
    warp = here["是经线"]

    def of(x, y):
        return t.node("ShaderNodeMix", {0: warp, 2: y, 3: x}).outputs[0]

    run, own = of(v, u), m("MULTIPLY_ADD", warp, 71.3, m("FLOOR", of(u, v)))
    twist = m("MULTIPLY_ADD", run, 1.6, m("MULTIPLY", m("ARCSINE", m("MULTIPLY", here["横"], 0.98)), 0.55))
    strand = t.node(
        "ShaderNodeCombineXYZ", {0: m("MULTIPLY", twist, 9.0), 1: m("MULTIPLY", run, 0.8), 2: own}
    )
    hair = t.node("ShaderNodeTexNoise", {"Vector": strand.outputs[0], "Scale": 1.0, "Detail": 2.0}).outputs[0]
    hair = m("MULTIPLY", m("SUBTRACT", hair, 0.5), i["纤维"])
    ply = m("MULTIPLY", m("SINE", m("MULTIPLY", twist, 2 * math.pi)), m("MULTIPLY", i["纤维"], 0.22))

    # The normal of a round thread that bends down at its ends.
    tilt = m(
        "ADD", m("MULTIPLY", here["横"], m("MULTIPLY", i["圆"], 0.75)), m("MULTIPLY_ADD", hair, 1.6, ply)
    )
    fall = m("MULTIPLY", m("MULTIPLY", here["顺"], i["圆"]), m("DIVIDE", 0.9, i["一轮"]))
    cross = t.either(warp, up, side)
    along = t.either(warp, side, up)
    bent = vec("ADD", normal, vec("ADD", vec("SCALE", cross, tilt), vec("SCALE", along, fall)))

    # Colour: each thread took the dye a little differently; between fibres and deep down it is darker.
    luck = t.node("ShaderNodeTexWhiteNoise", {"W": own}, noise_dimensions="1D").outputs["Value"]
    shade = m("MULTIPLY_ADD", m("SUBTRACT", luck, 0.5), m("MULTIPLY", i["不匀"], 0.22), 1.0)
    shade = m("MULTIPLY", shade, m("MULTIPLY_ADD", hair, 0.7, 1.0))
    shade = m("MULTIPLY", shade, m("MULTIPLY_ADD", t.step(here["高"], -0.45, 0.3), 0.55, 0.45))
    out = {0: warp, 1: vec("NORMALIZE", bent), 2: shade, 3: dark, 4: here["缝"], 5: cross}
    t.node("NodeGroupOutput", out)
    return tree


def _loop(turns=6):
    """Half a stitch from the top of its loop to the foot, as points: x in stitches, y in rows."""
    out = []
    for k in range(turns + 1):
        s = 0.5 * k / turns
        out.append((s + 0.17 * math.sin(4 * math.pi * s), 0.78 * math.cos(2 * math.pi * s)))
    return out


def knit_group():
    """Plain knitting, as tights are made: one thread in loops, each row hung in the one below.

    The nearest point of the thread is looked for along the drawn loop, in the three rows that can reach here.
    """
    tree, new = toon_nodes._group(KNIT, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    for name, value in (("线多密", 100.0), ("线粗", 0.12), ("不匀", 1.0)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    for name, kind in (("Normal", "Vector"), ("深浅", "Float"), ("缝", "Float"), ("横着线", "Vector")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    geo = t.node("ShaderNodeNewGeometry").outputs
    side, up = (
        t.node("ShaderNodeNormalMap", {"Color": c}).outputs[0] for c in ((1, 0.5, 0.5, 1), (0.5, 1, 0.5, 1))
    )
    place = vec("SCALE", t.node("ShaderNodeTexCoord").outputs["UV"], i["线多密"])
    drift = t.node("ShaderNodeTexNoise", {"Vector": place, "Scale": 0.09, "Detail": 2.0}).outputs
    sway = vec("SCALE", vec("SUBTRACT", drift["Color"], (0.5, 0.5, 0.5)), m("MULTIPLY", i["不匀"], 0.5))
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: vec("ADD", place, sway)}).outputs
    # A stitch is the same to both sides of its middle.
    x = m("SUBTRACT", m("FRACT", u), 0.5)
    left, x = m("SIGN", x), m("ABSOLUTE", x)
    y = m("FRACT", v)
    points = _loop()
    near, off_x, off_y = 9.0, 0.0, 0.0
    for row in (-1, 0, 1):
        for (ax, ay), (bx, by) in itertools.pairwise(points):
            ay, by = ay + row + 0.5, by + row + 0.5
            if max(ay, by) < -0.3 or min(ay, by) > 1.3:
                continue
            dx, dy = bx - ax, by - ay
            px, py = m("SUBTRACT", x, ax), m("SUBTRACT", y, ay)
            k = m("MULTIPLY_ADD", px, dx / (dx * dx + dy * dy), m("MULTIPLY", py, dy / (dx * dx + dy * dy)))
            k = m("MINIMUM", m("MAXIMUM", k, 0.0), 1.0)
            ex, ey = m("MULTIPLY_ADD", k, -dx, px), m("MULTIPLY_ADD", k, -dy, py)
            far = m("SQRT", m("MULTIPLY_ADD", ex, ex, m("MULTIPLY", ey, ey)))
            closer = m("LESS_THAN", far, near)
            near = m("MINIMUM", far, near)
            off_x = t.node("ShaderNodeMix", {0: closer, 2: off_x, 3: ex}).outputs[0]
            off_y = t.node("ShaderNodeMix", {0: closer, 2: off_y, 3: ey}).outputs[0]
    # Seen at a slant the gaps close up, but a thread stays as thick as it is.
    face = m("MAXIMUM", m("ABSOLUTE", vec("DOT_PRODUCT", geo["Normal"], geo["Incoming"])), 0.12)
    thick = m("MULTIPLY", i["线粗"], m("POWER", face, -0.75))
    slim = m("DIVIDE", near, m("MAXIMUM", thick, 1e-4))
    gap = m("GREATER_THAN", slim, 1.0)
    long = m("MAXIMUM", near, 1e-5)
    way = vec("SCALE", side, m("DIVIDE", m("MULTIPLY", off_x, left), long))
    way = vec("ADD", way, vec("SCALE", up, m("DIVIDE", off_y, long)))
    bent = vec("ADD", geo["Normal"], vec("SCALE", way, m("MULTIPLY", m("MINIMUM", slim, 1.0), 0.9)))
    shade = m("MULTIPLY_ADD", m("SUBTRACT", drift["Factor"], 0.5), m("MULTIPLY", i["不匀"], 0.3), 1.0)
    t.node("NodeGroupOutput", {0: vec("NORMALIZE", bent), 1: shade, 2: gap, 3: way})
    return tree


def wrap(obj):
    """A UV for cloth that has none, taken for tubes that stand: round each part, and up it.

    Each part gets as many stitches round it at the top as at the bottom, as a stocking is knitted: they are
    narrower at the ankle. One side of the picture is one unit of the scene at the widest place.
    """
    mesh, world = obj.data, obj.matrix_world
    points = np.array([world @ v.co for v in mesh.vertices])
    part = np.arange(len(points))
    edges = np.array([e.vertices[:] for e in mesh.edges], dtype=int).reshape(-1, 2)
    while True:  # every point takes the lowest number among its neighbours until nothing changes
        low = part.copy()
        np.minimum.at(low, edges[:, 0], part[edges[:, 1]])
        np.minimum.at(low, edges[:, 1], part[edges[:, 0]])
        low = low[low]
        if (low == part).all():
            break
        part = low
    around, reach, tall = np.zeros(len(points)), np.zeros(len(points)), points[:, 2].copy()
    for one in np.unique(part):
        its = np.flatnonzero(part == one)
        z = points[its, 2]
        rungs = np.linspace(z.min(), z.max() + 1e-9, 24)
        slot = np.clip(np.digitize(z, rungs) - 1, 0, 22)
        full = [k for k in range(23) if (slot == k).any()]
        boxes = [points[its[slot == k], :2] for k in full]
        middle = np.array([(b.min(axis=0) + b.max(axis=0)) / 2 for b in boxes])
        at = [(rungs[k] + rungs[k + 1]) / 2 for k in full]
        # A foot sticks out below the ankle: it is measured from there, and the rows go on along it.
        wide = np.array([np.ptp(b, axis=0).max() / 2 for b in boxes])
        ankle = int(wide[: max(len(full) // 3, 1)].argmin())
        foot = ankle > 0 and wide[:ankle].max() > 1.5 * wide[ankle]
        if foot:
            middle[:ankle] = middle[ankle]
        off = points[its, :2] - np.stack([np.interp(z, at, middle[:, axis]) for axis in (0, 1)], axis=1)
        around[its] = np.arctan2(off[:, 0], -off[:, 1]) / math.tau  # the seam is at the back
        far = np.linalg.norm(off, axis=1)
        reach[its] = math.tau * np.percentile(far[z >= at[ankle]] if foot else far, 90)
        if foot:
            below = np.clip((at[ankle] - z) / wide[ankle], 0, 1)  # bit by bit, or a row tears open
            tall[its] -= below * np.maximum(far - wide[ankle], 0)
    layer = mesh.uv_layers.new(name="mrelay_线")
    for face in mesh.polygons:
        ids = [mesh.loops[k].vertex_index for k in face.loop_indices]
        turn = around[ids]
        turn = np.where(turn - turn.max() < -0.5, turn + 1, turn)  # over the seam
        for k, v, a in zip(face.loop_indices, ids, turn, strict=True):
            layer.data[k].uv = a * reach[v], tall[v]


def key_light(ctx, name=""):
    """The light the threads throw shadows from: the one named, else a sun, else the strongest there is."""
    lights = [o for o in ctx.scene.objects if o.type == "LIGHT" and not o.hide_render]
    if name:
        lights = [o for o in lights if o.name == name]
        if not lights:
            raise ValueError(f"没有这盏灯：{name}")
    return max(lights, key=lambda o: (o.data.type == "SUN", o.data.energy), default=None)


def towards(t, light):
    """The way to the light, as a socket that follows it."""
    sun = light.data.type == "SUN"
    aim = t.node("ShaderNodeCombineXYZ")
    aim.label = f"朝着 {light.name}"
    for axis in range(3):
        driver = aim.inputs[axis].driver_add("default_value").driver
        driver.type = "SCRIPTED"
        var = driver.variables.new()
        var.name, var.targets[0].id = "v", light
        var.targets[0].data_path = f"matrix_world[{2 if sun else 3}][{axis}]"
        driver.expression = "v"
    way = aim.outputs[0]
    if not sun:
        way = t.vec("SUBTRACT", way, t.node("ShaderNodeNewGeometry").outputs["Position"])
    return t.vec("NORMALIZE", way)
