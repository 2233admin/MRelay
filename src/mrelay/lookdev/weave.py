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

from . import joint, toon_nodes

RELIEF, GROUP, KNIT, VERSION = "MRelay 线高", "MRelay 织法", "MRelay 针织", 5
PULL, WORN, PULLED = "MRelay 布拉多开", "MRelay 穿旧", "mrelay_wide"
RIBS = "mrelay_ribs"  # round the hand that pulls (cosine, sine), and how far the cloth is lifted there
BULGE, TOE, FIT = (
    "mrelay_bulge",
    "mrelay_toe",
    "mrelay_fit",
)  # how far the skin stands out here; the thicker toe of a stocking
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


SLANT = 1.45  # how much more thread light meets than one who looks straight at it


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
    socket(tree, "Normal", "NodeSocketVector")
    for name, value in (("线多密", 100.0), ("线粗", 0.12), ("不匀", 1.0)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    for name, kind in (
        ("Normal", "Vector"),
        ("深浅", "Float"),
        ("缝", "Float"),
        ("横着线", "Vector"),
        ("闪", "Float"),
    ):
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
    # No two rows took quite the same thread: from afar these are the fine lines round the leg.
    luck = t.node("ShaderNodeTexWhiteNoise", {"W": m("FLOOR", v)}, noise_dimensions="1D").outputs["Value"]
    band = t.node("ShaderNodeTexNoise", {"W": m("MULTIPLY", v, 0.21), "Detail": 2.0}, noise_dimensions="1D")
    uneven = m("ADD", m("MULTIPLY", luck, 0.5), m("SUBTRACT", band.outputs["Factor"], 0.75))
    own = m("MULTIPLY", i["线粗"], m("MULTIPLY_ADD", uneven, m("MULTIPLY", i["不匀"], 0.3), 1.0))
    thick = m("MULTIPLY", own, m("POWER", face, -1.15))
    slim = m("DIVIDE", near, m("MAXIMUM", thick, 1e-4))
    gap = m("GREATER_THAN", slim, 1.0)
    long = m("MAXIMUM", near, 1e-5)
    way = vec("SCALE", side, m("DIVIDE", m("MULTIPLY", off_x, left), long))
    way = vec("ADD", way, vec("SCALE", up, m("DIVIDE", off_y, long)))
    bent = vec("ADD", i["Normal"], vec("SCALE", way, m("MULTIPLY", m("MINIMUM", slim, 1.0), 0.9)))
    shade = m("MULTIPLY_ADD", m("SUBTRACT", drift["Factor"], 0.5), m("MULTIPLY", i["不匀"], 0.3), 1.0)
    # Here and there a stitch lies just so that it glints.
    cell = t.node("ShaderNodeCombineXYZ", {0: m("FLOOR", u), 1: m("FLOOR", v)}).outputs[0]
    glint = t.node("ShaderNodeTexWhiteNoise", {"Vector": cell}, noise_dimensions="2D").outputs["Value"]
    glint = m("MULTIPLY_ADD", t.step(glint, 0.985, 1.0), m("MULTIPLY", i["不匀"], 5.0), 1.0)
    t.node("NodeGroupOutput", {0: vec("NORMALIZE", bent), 1: shade, 2: gap, 3: way, 4: glint})
    return tree


CLOSE = 2.0  # mm: nearer than that no shadow map tells the cloth from the skin


def veil(t, thick, own):
    """How much light the cloth lets on to skin that it lies on.

    The skin is seen through the cloth, but the light it is seen by came through the cloth as well. Eevee's
    shadows cannot tell the two apart, half a mm from one another, and lit the skin as if it were bare.
    So where the cloth lies on the skin this is reckoned here, for every engine alike, and `from_skin` leaves
    out the shadow, which Cycles would throw on top. Where a hand lifts the cloth, shadows do it.
    """
    m = t.math
    long = 4 * sum(math.dist(a, b) for a, b in itertools.pairwise(_loop()))  # both sides of a whole stitch
    # Light comes from all sides, so on the average it meets the threads aslant.
    open_ = m("EXPONENT", m("MULTIPLY", thick, -SLANT * long))
    shut = m("MULTIPLY", m("SUBTRACT", 1.0, open_), own)
    ribs = t.node("ShaderNodeAttribute", attribute_name=RIBS).outputs["Vector"]
    lifted = t.step(t.node("ShaderNodeSeparateXYZ", {0: ribs}).outputs[2], 0.01, 0.06)
    return m("SUBTRACT", 1.0, m("MULTIPLY", shut, m("SUBTRACT", 1.0, lifted)))


def from_skin(t, unit):
    """1 for light on its way between the cloth and the skin right under it."""
    path, m = t.node("ShaderNodeLightPath").outputs, t.math
    near = m("LESS_THAN", path["Ray Length"], m("MULTIPLY", unit, CLOSE))
    return m("MULTIPLY", near, m("SUBTRACT", 1.0, path["Is Camera Ray"]))


def _tubes(points, faces, cuts=64):
    """Which tube each point is on, and for each tube [(height, middle, half its width)].

    The mesh is cut through at many heights. Between two cuts lie pieces of its skin; a piece that has one
    ring above and one below carries a tube on, one with two about as large, as at the hip, ends it. Small
    rings, of toes and thumbs, go with what they sprout from.
    """
    z = points[:, 2]
    step = max(np.ptp(z), 1e-9) / cuts
    foot = z.min() - 0.37 * step  # so that no cut goes just through a flat rim
    band = np.floor((z - foot) / step).astype(int)
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = a = parent[parent[a]]
        return a

    def join(a, b):
        parent[find(a)] = find(b)

    crossing = {}  # (cut, edge): where
    for face in faces:
        at = [("point", v) for v in face]
        inside = {}
        for k, v in enumerate(face):
            inside.setdefault(band[v], []).append(at[k])
        rings = {}
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            low, high = (a, b) if band[a] <= band[b] else (b, a)
            for cut in range(band[low] + 1, band[high] + 1):
                key = cut, min(a, b), max(a, b)
                if key not in crossing:
                    share = (foot + cut * step - z[low]) / (z[high] - z[low])
                    crossing[key] = points[low, :2] * (1 - share) + points[high, :2] * share
                rings.setdefault(cut, []).append(key)
                inside.setdefault(cut - 1, []).append(("under", *key))
                inside.setdefault(cut, []).append(("over", *key))
        for ring in rings.values():
            for other in ring[1:]:
                join(ring[0], other)
        for piece in inside.values():
            for other in piece[1:]:
                join(piece[0], other)
    rings, touching = {}, {}
    for key, place in crossing.items():
        ring = find(key)
        rings.setdefault(ring, (key[0], []))[1].append(place)
        for side in ("under", "over"):  # the piece that lies under this ring, and the one over it
            touching.setdefault(find((side, *key)), {}).setdefault(side, set()).add(ring)
    size = {k: float(np.ptp(np.array(p), axis=0).max()) / 2 for k, (_, p) in rings.items()}
    links = []
    for piece, sides in touching.items():
        for its in sides.values():
            most = max(size[k] for k in its)
            large = [k for k in its if size[k] >= 0.4 * most]
            links += [(piece, k) for k in its if k not in large or len(large) == 1]
    for a, b in links:
        join(a, b)
    names, part, shape = {}, np.zeros(len(points), dtype=int), {}
    for v in range(len(points)):
        part[v] = names.setdefault(find(("point", v)), len(names))
    for ring, (cut, places) in rings.items():
        tube = names.get(find(ring))
        if tube is not None:
            box = np.array(places)
            middle = (box.min(axis=0) + box.max(axis=0)) / 2
            shape.setdefault(tube, {}).setdefault(cut, []).append((size[ring], tuple(middle)))
    # Where a small ring lies beside a large one at the same height the large one says where the middle is.
    return part, {
        tube: [(foot + cut * step, np.array(max(its)[1]), max(its)[0]) for cut, its in sorted(by.items())]
        for tube, by in shape.items()
    }


def wrap(obj):
    """A UV for cloth that has none, taken for tubes that stand: round each part, and up it.

    Each part gets as many stitches round it at the top as at the bottom, as a stocking is knitted: they are
    narrower at the ankle. One side of the picture is one unit of the scene at the widest place.
    """
    mesh, world = obj.data, obj.matrix_world
    points = np.array([world @ v.co for v in mesh.vertices])
    part, tubes = _tubes(points, [tuple(f.vertices) for f in mesh.polygons])
    around, reach, tall = np.zeros(len(points)), np.zeros(len(points)), points[:, 2].copy()
    toe, on_foot = np.zeros(len(points)), np.zeros(len(points))
    for one in np.unique(part):
        its = np.flatnonzero(part == one)
        z = points[its, 2]
        its_box = points[its, :2]
        plain = [
            (z.mean(), (its_box.min(axis=0) + its_box.max(axis=0)) / 2, np.ptp(its_box, axis=0).max() / 2)
        ]
        rings = tubes.get(one, plain)
        at, middle = [r[0] for r in rings], np.array([r[1] for r in rings])
        wide = np.array([max(r[2], 1e-9) for r in rings])
        # A foot sticks out below the ankle: it is measured from there, and the rows go on along it.
        ankle = int(wide[: max(len(rings) // 3, 1)].argmin())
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
            on_foot[its] = below
            low = tall[its].min()
            toe[its] = np.clip((low + 0.62 * wide[ankle] - tall[its]) / (0.08 * wide[ankle]), 0, 1)
    if (mark := mesh.attributes.get(TOE)) is None:
        mark = mesh.attributes.new(TOE, "FLOAT", "POINT")
    mark.data.foreach_set("value", toe)
    layer = mesh.uv_layers.new(name="mrelay_线")
    for face in mesh.polygons:
        ids = [mesh.loops[k].vertex_index for k in face.loop_indices]
        turn = around[ids]
        turn = np.where(turn - turn.max() < -0.5, turn + 1, turn)  # over the seam
        for k, v, a in zip(face.loop_indices, ids, turn, strict=True):
            layer.data[k].uv = a * reach[v], tall[v]
    # A foot is knitted to its shape: laid on it the picture is drawn out, but the cloth is not.
    real, flat = np.zeros(len(points)), np.full(len(points), 1e-12)
    for face in mesh.polygons:
        at = np.array([layer.data[k].uv[:] for k in face.loop_indices])
        ids, (x, y) = list(face.vertices), at.T
        corner = points[ids]
        size = np.linalg.norm(np.cross(corner[1:-1] - corner[0], corner[2:] - corner[0]).sum(axis=0)) / 2
        real[ids] += size
        flat[ids] += abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    drawn = np.clip(np.sqrt(real / flat), 0.2, 20.0)
    if (mark := mesh.attributes.get(FIT)) is None:
        mark = mesh.attributes.new(FIT, "FLOAT", "POINT")
    mark.data.foreach_set("value", 1.0 + on_foot * (drawn / 0.92 - 1.0))


def pull_group():
    """How much wider the cloth lies here than knitted: its size against that in the picture."""
    tree, new = toon_nodes._group(PULL, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry")
    toon_nodes._socket(tree, "图", "NodeSocketString")
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    m, i = t.math, t.node("NodeGroupInput").outputs
    own = t.node("GeometryNodeObjectInfo", {0: t.node("GeometryNodeSelfObject").outputs[0]}).outputs[
        "Transform"
    ]
    place = t.node("GeometryNodeInputPosition").outputs[0]
    real = t.node("FunctionNodeTransformPoint", {0: place, 1: own}).outputs[0]
    real = t.node("GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Position": real}).outputs[0]
    # Every face for itself, laid flat where it is in the picture.
    loose = t.node("GeometryNodeSplitEdges", {0: i["Geometry"]}).outputs[0]
    uv = t.node("GeometryNodeInputNamedAttribute", {0: i["图"]}, data_type="FLOAT_VECTOR").outputs[0]
    flat = t.node("GeometryNodeSetPosition", {"Geometry": loose, "Position": uv}).outputs[0]
    area = t.node("GeometryNodeInputMeshFaceArea").outputs[0]
    index = t.node("GeometryNodeInputIndex").outputs[0]
    now, knit = (
        t.node(
            "GeometryNodeSampleIndex", {"Geometry": g, "Value": area, "Index": index}, domain="FACE"
        ).outputs[0]
        for g in (real, flat)
    )
    wide = m("SQRT", m("DIVIDE", now, m("MAXIMUM", knit, 1e-14)))
    given = {"Geometry": i["Geometry"], "Name": PULLED, "Value": wide}
    kept = t.node("GeometryNodeStoreNamedAttribute", given, domain="FACE").outputs[0]
    # Cloth does not give in steps from face to face.
    soft = t.node("GeometryNodeInputNamedAttribute", {0: PULLED}, data_type="FLOAT").outputs[0]
    soft = t.node("GeometryNodeBlurAttribute", {"Value": soft, "Iterations": 4}).outputs[0]
    fit = t.node("GeometryNodeInputNamedAttribute", {0: FIT}, data_type="FLOAT").outputs[0]
    soft = m("DIVIDE", soft, m("ADD", fit, m("LESS_THAN", fit, 1e-6)))
    fix = t.node("GeometryNodeInputNamedAttribute", {0: joint.FIX}, data_type="FLOAT").outputs[0]
    soft = m("MULTIPLY", soft, m("ADD", fix, m("LESS_THAN", fix, 1e-6)))
    given = {"Geometry": kept, "Name": PULLED, "Value": soft}
    kept = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    # Over a knee, a heel or a toe it is drawn thin: how far the skin stands out of what lies round it.
    place = t.node("GeometryNodeInputPosition").outputs[0]
    smooth = t.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    t.put(next(k for k in smooth.inputs if k.enabled), place)
    smooth.inputs["Iterations"].default_value = 24
    round_ = next(k for k in smooth.outputs if k.enabled)
    out_ = t.vec(
        "DOT_PRODUCT", t.vec("SUBTRACT", place, round_), t.node("GeometryNodeInputNormal").outputs[0]
    )
    given = {"Geometry": kept, "Name": BULGE, "Value": out_}
    kept = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    t.node("NodeGroupOutput", {0: kept})
    return tree


def measure(obj, on=True):
    """Puts the measuring behind everything that bends the object, or takes it off."""
    for mod in [k for k in obj.modifiers if k.type == "NODES" and k.node_group and k.node_group.name == PULL]:
        obj.modifiers.remove(mod)
    if on and obj.data.uv_layers.active:
        mod = obj.modifiers.new("布拉多开", "NODES")
        mod.node_group = pull_group()
        key = next(s.identifier for s in mod.node_group.interface.items_tree if s.name == "图")
        getattr(mod.properties.inputs, key).value = obj.data.uv_layers.active.name
    obj.update_tag()


def worn_group():
    """What wearing does to knitting: pulled it opens, pushed together it closes, rubbed it pills."""
    tree, new = toon_nodes._group(WORN, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    for name, value in (
        ("线粗", 0.12),
        ("布一格", 1.0),
        ("毫米", 0.001),
        ("松紧", 1.0),
        ("起褶", 1.0),
        ("起球", 0.0),
    ):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    for name, kind in (("线粗", "Float"), ("球", "Float"), ("Normal", "Vector")):
        socket(tree, name, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    wide = t.node("ShaderNodeAttribute", attribute_name=PULLED).outputs["Factor"]
    wide = m("ADD", wide, m("MULTIPLY", m("LESS_THAN", wide, 1e-6), i["布一格"]))  # not measured: as knitted
    wide = m("MAXIMUM", m("MINIMUM", m("DIVIDE", wide, i["布一格"]), 3.0), 0.3)
    out = t.node("ShaderNodeAttribute", attribute_name=BULGE).outputs["Factor"]
    out = m("DIVIDE", out, m("MULTIPLY", m("MAXIMUM", i["毫米"], 1e-9), 1.6))
    wide = m(
        "MULTIPLY", wide, m("ADD", 1.0, m("MULTIPLY", m("MINIMUM", m("MAXIMUM", out, -0.25), 1.0), 0.45))
    )
    toe = t.node("ShaderNodeAttribute", attribute_name=TOE).outputs["Factor"]
    # The thread stays as thick as it is while its loops grow. Drawn out hard it gets thinner as well.
    thick = m("DIVIDE", i["线粗"], m("POWER", wide, m("MULTIPLY", i["松紧"], 1.35)))
    thick = m("MULTIPLY", thick, m("MULTIPLY_ADD", toe, 0.75, 1.0))
    # Where a hand pulls, threads bunch in fine lines that run to it, with clear cloth between.
    ribs = t.node("ShaderNodeAttribute", attribute_name=RIBS).outputs["Vector"]
    lifted = t.node("ShaderNodeSeparateXYZ", {0: ribs}).outputs[2]
    spokes = {"Vector": vec("MULTIPLY", ribs, (1.0, 1.0, 0.0)), "Scale": 16.0, "Detail": 3.0}
    spokes = m("SUBTRACT", t.node("ShaderNodeTexNoise", spokes).outputs["Factor"], 0.5)
    spokes = m("MULTIPLY", m("MULTIPLY", spokes, 3.2), t.step(lifted, 0.02, 0.3))
    thick = m("MULTIPLY", thick, m("MAXIMUM", m("ADD", 1.0, spokes), 0.25))
    at = t.node("ShaderNodeTexCoord").outputs["UV"]
    at = vec("SCALE", at, m("DIVIDE", 1.0, m("MAXIMUM", i["毫米"], 1e-9)))
    tight = t.step(wide, 0.92, 0.6)
    line = vec("MULTIPLY", at, (0.028, 0.16, 0.0))  # folds lie round the leg
    fold = t.node("ShaderNodeTexNoise", {"Vector": line, "Scale": 1.0, "Detail": 2.0, "Distortion": 0.6})
    fold = m("ABSOLUTE", m("MULTIPLY_ADD", fold.outputs["Factor"], 2.0, -1.0))
    fold = m("MULTIPLY", m("SUBTRACT", 1.0, m("SQRT", fold)), m("MULTIPLY", tight, i["起褶"]))
    # A stocking knows where its joints are: there the folds lie as its shape has them.
    bent, knows = joint.shaded(t, i["毫米"])
    fold = m("MULTIPLY", fold, m("SUBTRACT", 1.0, knows))
    # On a ridge one looks through the cloth aslant and twice.
    twice = m("DIVIDE", bent, m("MAXIMUM", i["毫米"], 1e-9))
    thick = m("MULTIPLY", thick, m("MULTIPLY_ADD", m("MINIMUM", twice, 2.0), 0.55, 1.0))
    # Pills: small balls of broken fibre, thick in some places and none in others.
    cells = t.node("ShaderNodeTexVoronoi", {"Vector": at, "Scale": 0.3}).outputs
    luck = t.node("ShaderNodeSeparateColor", {0: cells["Color"]}).outputs
    rubbed = t.step(t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.035}).outputs["Factor"], 0.4, 0.65)
    size = m("MULTIPLY_ADD", luck[1], 0.09, 0.05)
    ball = m("SUBTRACT", 1.0, m("DIVIDE", cells["Distance"], size))
    ball = m("MULTIPLY", ball, m("LESS_THAN", luck[0], m("MULTIPLY", rubbed, i["起球"])))
    ball = m("SQRT", m("MAXIMUM", ball, 0.0))
    fuzz = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 6.0, "Detail": 4.0}).outputs["Factor"]
    high = m("ADD", m("MULTIPLY", fold, 2.2), m("MULTIPLY", ball, m("MULTIPLY_ADD", fuzz, 0.7, 0.35)))
    bump = t.node(
        "ShaderNodeBump", {"Height": m("MULTIPLY_ADD", high, i["毫米"], bent), "Distance": 1.0}
    ).outputs[0]
    t.node("NodeGroupOutput", {0: thick, 1: t.step(ball, 0.12, 0.3), 2: bump})
    return tree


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
