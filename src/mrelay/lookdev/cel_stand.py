# SPDX-License-Identifier: GPL-3.0-only
"""The camera stand: cels laid over the background, lit from above and from behind, and shot on film.

The passes of the cel material are put together again here, layer by layer. In between, the borders of the
tones are smoothed in the picture: the average of a tone over a small window, asked for one half, drops
spots and rounds corners, and as that average falls evenly across a border it also tells how far off the
border is, which gives a coloured trace line of even width. After the layers come what happens on a real
stand and in the film: the cel's shadow on the background, light through a mask from below, red halos round
it, grain, an unsteady gate.
"""

from __future__ import annotations

import bpy

from . import cel_film, cel_nodes, pencil_paint, toon_nodes

NAME = "MRelay · 摄影台"
# From the bottom up. The last one adds light, the others lie over what is below.
LAYERS = ("背景", "投影", "底色", "一号影", "二号影", "高光", "色线", "线", "透过光")


class _Stand(pencil_paint._Frame):
    def __init__(self, tree, passes, high):
        super().__init__(tree, passes["Image"], high)
        self.passes = passes
        # Things that are not cels shine too, and only an edge has both in one pixel.
        cel = self.math("GREATER_THAN", passes["cel_cover"], 0.0)
        self.own = self.vec("SCALE", passes["Glossy Direct"], cel)
        self.frame = self.node("CompositorNodeSceneTime").outputs["Frame"]

    def parts(self, image):
        return self.node("CompositorNodeSeparateColor", {0: image}).outputs

    def less(self, value):
        return self.math("SUBTRACT", 1.0, value)

    def times(self, a, b):
        return self.math("MULTIPLY", a, b)

    def power(self, color, by):
        safe = self.vec("MAXIMUM", color, (0.0, 0.0, 0.0))
        return self.vec("POWER", safe, (by, by, by))

    def over(self, below, layer):
        """A layer is its colour, already times its cover, and the cover."""
        return self.vec("ADD", self.vec("SCALE", below, self.less(layer[1])), layer[0])

    def dice(self, seed, cell=None):
        """Even chances from 0 to 1, new in every frame; one for each cell of the picture if given."""
        at = self.vec("ADD", cell or (0.0, 0.0, 0.0), (0.0, 0.0, float(seed)))
        lift = self.node("ShaderNodeCombineXYZ", {2: self.times(self.frame, 17.31)}).outputs[0]
        at = {"Vector": self.vec("ADD", at, lift)}  # in the compositor it is flat unless told otherwise
        return self.node("ShaderNodeTexWhiteNoise", at, noise_dimensions="3D").outputs


def _tones(t, v):
    """The three masks with smooth borders, the line along them, and the colour of the lightest one."""
    p, unit = t.passes, t.unit
    wide = v["trace"] * unit
    size = max(round(v["round"] * unit), round(wide) + 1 if v["trace"] > 0 else 0)
    whole = t.math("DIVIDE", 1.0, t.math("MAXIMUM", p["cel_cover"], 1e-4))
    facing, deep, shine, _ = t.parts(t.vec("SCALE", p["cel_tones"], whole))
    reached, patch, *_ = t.parts(t.vec("SCALE", p["Diffuse Direct"], whole))
    patch = t.times(t.math("MINIMUM", patch, 1.0), t.math("GREATER_THAN", p["cel_cover"], 0.0))
    lit = t.math("MAXIMUM", t.math("MINIMUM", reached, 1.0), t.math("SUBTRACT", facing, 1.0))
    lit = t.math("MINIMUM", t.math("MINIMUM", facing, 1.0), lit)
    shine = t.math("MINIMUM", shine, lit)
    high = t.math("MAXIMUM", shine, patch)

    def even(image, wide=size):
        """The average around, of the same surface only."""
        if not wide:
            return image
        values = {"Image": image, "Determinator": p["cel_who"], "Size": wide, "Threshold": 0.02}
        return t.node("CompositorNodeBilateralblur", values).outputs[0]

    image = even(t.node("CompositorNodeCombineColor", {0: t.less(lit), 1: deep, 2: high}).outputs[0])
    fall = 1.0 / (2 * size + 1)
    masks, lines = [], []
    soft = t.parts(t.vec("SCALE", p["cel_soft"], whole))
    for k, (share, raw) in enumerate(zip(list(t.parts(image))[:3], (t.less(lit), deep, high), strict=True)):
        hard = t.step(share, 0.5 - fall * 0.7, 0.5 + fall * 0.7) if size else share
        # A tone that goes over softly has no border to smooth.
        masks.append(t.math("ADD", t.times(hard, t.less(soft[k])), t.times(raw, soft[k]), clamp=True))
        off = t.math("DIVIDE", t.math("ABSOLUTE", t.math("SUBTRACT", share, 0.5)), fall)
        line = t.less(t.step(off, wide / 2 - 0.6, wide / 2 + 0.6))
        lines.append(t.times(line, t.less(soft[k])))
    trace = t.math("MAXIMUM", lines[0], t.times(lines[2], v["trace_light"])) if v["trace"] > 0 else 0.0
    # Where another lamp lies, what is seen there has its colour. The smoothed border reaches a little further
    # than the patch, so the colour is carried over from the nearest of it.
    near = max(size, 1) + 1
    there = t.parts(even(t.node("CompositorNodeCombineColor", {0: patch, 1: shine}).outputs[0], near))
    around = even(t.vec("SCALE", t.own, t.times(patch, whole)), near)
    around = t.vec("SCALE", around, t.math("DIVIDE", 1.0, t.math("MAXIMUM", there[0], 1e-4)))
    around = t.either(t.math("GREATER_THAN", patch, 0.99), t.vec("SCALE", around, p["cel_cover"]), t.own)
    lead = t.math("SUBTRACT", there[0], t.math("ADD", there[1], 1e-3))
    neon = t.step(lead, -0.7 / near, 0.7 / near)
    return masks, trace, t.either(neon, p["cel_light"], around)


def _background(t, line, cover, soft):
    """What lies behind the cels: seen where nothing covers it, and guessed from there where something does.

    A pixel the cels cover in part is guessed too. Taking the cel's share out of it would leave a rim of
    noise.
    """
    clear = t.math("LESS_THAN", t.math("MAXIMUM", line[1], cover), 0.01)
    here = t.vec("SCALE", t.passes["Image"], clear)

    def spread(size):
        share = t.math("MAXIMUM", t.blur(clear, size), 1e-4)
        return t.vec("SCALE", t.blur(here, size), t.math("DIVIDE", 1.0, share)), share

    near, there = spread(2.0)
    guess = t.either(t.step(there, 0.0, 0.1), spread(40.0)[0], near)
    if soft > 0:  # the background lies deeper than the lens is set to
        blurred, there = spread(soft)
        return t.either(t.step(there, 0.0, 0.1), guess, blurred)
    return t.either(clear, guess, here)


def layers(t, v):
    """(name, colour times cover, cover), from the bottom up."""
    p = t.passes
    cover = p["cel_cover"]
    line = ((0.0, 0.0, 0.0), 0.0)
    if "Grease Pencil" in p:
        line = (p["Grease Pencil"], t.parts(p["Grease Pencil"])["Alpha"])
    covered = line
    if v["carbon"] > 0 and "Grease Pencil" in p:
        line = _carbon(t, v, line)
    (shade, deep, light), trace, bright = _tones(t, v)
    ground = _background(t, covered, cover, v["ground_blur"])
    if v["ground_paint"] > 0:
        ground = _gouache(t, ground, v["ground_paint"])
    out = [("背景", ground, 1.0)]
    top = t.math("ADD", line[1], t.times(cover, t.less(line[1])))
    if v["drop"] > 0:
        far = v["drop_distance"]
        thrown = t.shift(t.blur(top, v["drop_blur"]), far * 0.7, -far)
        out.append(("投影", (0.0, 0.0, 0.0), t.times(thrown, v["drop"])))
    out.append(("底色", p["cel_base"], cover))
    painted = (("一号影", p["cel_shade"], shade), ("二号影", p["cel_deep"], deep), ("高光", bright, light))
    for name, color, mask in painted:
        out.append((name, t.vec("SCALE", color, mask), t.times(cover, mask)))
    if v["trace"] > 0:
        trace = t.times(trace, v["trace_opacity"])
        out.append(("色线", t.vec("SCALE", p["cel_trace"], trace), t.times(cover, trace)))
    out.append(("线", *line))
    if v["glow"] > 0:
        out.append(("透过光", _through(t, v, line), 0.0))
    return out


def _through(t, v, line):
    """Light from under the stand through a hole in a black mask: it burns out, and spreads in the lens."""
    light = t.vec("SCALE", t.passes["cel_glow"], t.less(line[1]))
    total = light
    for size, share in ((3.0, 0.55), (10.0, 0.4), (32.0, 0.35), (90.0, 0.25)):
        total = t.vec("ADD", total, t.vec("SCALE", t.blur(light, size * v["glow_size"]), share))
    return t.vec("SCALE", total, v["glow"])


def _carbon(t, v, line):
    """A pencil drawing burnt onto the cel by a tracing machine: grains of carbon, thick here and thin there.

    It is another print for each drawing, so it changes as often as the drawings do.
    """
    turn = t.times(t.math("FLOOR", t.math("DIVIDE", t.frame, float(v["hold"]))), 3.7)
    at = t.vec("ADD", t.place, t.node("ShaderNodeCombineXYZ", {0: turn, 1: turn}).outputs[0])

    def cloud(size, detail, seed):
        values = {"Vector": t.vec("ADD", at, (seed, seed, seed)), "Scale": 1.0 / size, "Detail": detail}
        return t.math("SUBTRACT", t.node("ShaderNodeTexNoise", values).outputs[0], 0.5)

    much, cover = v["carbon"], line[1]
    ragged = t.math(
        "ADD", t.times(cloud(0.9, 2.0, 5.0), 1.5 * much), t.times(cloud(7.0, 2.0, 9.0), 0.7 * much)
    )
    # Only the rim and what is thin already can break: the noise moves the border of the ink.
    rim = t.math("ADD", cover, ragged)
    ink = t.step(rim, 0.5 - 0.42 / (1 + much), 0.5 + 0.42 / (1 + much))
    ink = t.times(ink, t.step(cover, 0.02, 0.2))
    grey = t.math("SUBTRACT", 1.0, t.times(t.math("MAXIMUM", cloud(14.0, 3.0, 2.0), 0.0), 1.1 * much))
    ink = t.times(ink, grey)
    color = t.vec("SCALE", line[0], t.math("DIVIDE", ink, t.math("MAXIMUM", cover, 1e-3)))
    return color, ink


def _gouache(t, image, much):
    """The background in poster colour: brush marks, uneven paint and the grain of the paper."""
    style = {k: x * much for k, x in pencil_paint.STYLES["水粉"].items()}
    style |= {"paper": 0.5 * min(much, 1.0), "border": 0.0, "amount": 1.0}
    return pencil_paint._paint(t, image, style)


def stack(t, sheets):
    image = None
    for _, color, cover in sheets:
        image = color if image is None else t.over(image, (color, cover))
    return image


def film(t, image, v):
    """What the lens, the film and the projector add. Works on light, before the screen's own curve."""
    if v["halation"] > 0:  # light goes through the film, comes back from its base, and is red by then
        bright = t.vec("MAXIMUM", t.vec("SUBTRACT", image, (0.75, 0.75, 0.75)), (0.0, 0.0, 0.0))
        bright = t.vec("MINIMUM", bright, (3.0, 3.0, 3.0))
        for size, color in ((5.0, (0.55, 0.16, 0.04)), (16.0, (0.4, 0.08, 0.02))):
            ring = t.vec("MULTIPLY", t.blur(bright, size), tuple(c * v["halation"] for c in color))
            image = t.vec("ADD", image, ring)
    if v["soft"] > 0:  # every copy from negative to print loses a little
        image = t.blur(image, v["soft"])
    if v["print"] > 0:
        image = cel_film.nodes(t, image, v["print"])
    if v["grain"] > 0:
        image = _grain(t, image, v["grain"])
    if v["dust"] > 0:
        image = _dust(t, image, v["dust"])
    if v["weave"] > 0:
        x, y = (t.times(t.math("SUBTRACT", t.dice(s)[0], 0.5), 2 * v["weave"]) for s in (3, 4))
        image = t.shift(image, x, y)
    return image


def _grain(t, image, much):
    pixel = t.node("CompositorNodeImageCoordinates", {"Image": t.passes["Image"]}).outputs["Pixel"]
    specks = t.vec("SUBTRACT", t.dice(7, pixel)["Color"], (0.5, 0.5, 0.5))
    # Dye clouds are larger than a pixel, and the three layers are not alike but not strangers either.
    specks = t.blur(specks, 0.42)
    grey = t.vec("DOT_PRODUCT", specks, (0.33, 0.33, 0.33))
    grey = t.node("ShaderNodeCombineXYZ", {0: grey, 1: grey, 2: grey}).outputs[0]
    specks = t.vec("ADD", t.vec("SCALE", specks, 0.45), grey)
    # Seen on the screen it is strongest in the middle greys; light is about the 2.2th power of that.
    safe = t.vec("MAXIMUM", image, (0.0, 0.0, 0.0))
    level = t.vec("DOT_PRODUCT", safe, (0.27, 0.6, 0.13))
    much = t.times(t.math("POWER", t.math("MAXIMUM", level, 0.004), 0.55), much * 0.5)
    return t.vec("MAXIMUM", t.vec("ADD", safe, t.vec("SCALE", specks, much)), (0.0, 0.0, 0.0))


def _dust(t, image, much):
    """Specks on the cels and the negative, others in every frame."""
    for seed, color, chance in ((21, (0.02, 0.02, 0.025), 0.02), (22, (0.9, 0.88, 0.84), 0.008)):
        cell = t.vec("SCALE", t.place, 1.0 / 24.0)
        corner = t.vec("FLOOR", cell)
        dice = t.dice(seed, corner)
        off = t.vec("SUBTRACT", t.vec("SUBTRACT", cell, corner), dice["Color"])
        off = t.vec("MULTIPLY", off, (24.0, 24.0, 0.0))
        spot = t.math("LESS_THAN", t.vec("LENGTH", off), 0.9)
        there = t.times(spot, t.math("LESS_THAN", dice["Value"], chance * much))
        image = t.either(t.times(there, 0.6), image, color)
    return image


def _inside(scene, v, apart):
    tree = bpy.data.node_groups.new(NAME, "CompositorNodeTree")
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
    for name in LAYERS if apart else ():
        toon_nodes._socket(tree, name, "NodeSocketColor", "OUTPUT")
    source = tree.nodes.new("CompositorNodeRLayers")
    source.scene = scene
    passes = {s.name: s for s in source.outputs if s.enabled}
    t = _Stand(tree, passes, scene.render.resolution_y * scene.render.resolution_percentage / 100)
    sheets = layers(t, v)
    out = t.node("NodeGroupOutput")
    if apart:
        for name, color, cover in sheets:
            x = t.node("ShaderNodeSeparateXYZ", {0: color}).outputs
            values = {"Red": x[0], "Green": x[1], "Blue": x[2], "Alpha": cover}
            t.put(out.inputs[name], t.node("CompositorNodeCombineColor", values).outputs[0])
    t.put(out.inputs["Image"], film(t, stack(t, sheets), v))
    return tree, [name for name, *_ in sheets]


def node_of(scene):
    tree = scene.compositing_node_group
    return next((n for n in tree.nodes if n.type == "GROUP" and n.get(NAME)), None) if tree else None


def lay(scene, v, apart=False):
    """Puts the stand first in the compositing; what comes after it stays. Gives the layers there are."""
    layer = scene.view_layers[0]
    cel_nodes.add_passes(layer)
    layer.update()
    inner, names = _inside(scene, v, apart)
    node = node_of(scene)
    if node is not None:
        old, node.node_tree = node.node_tree, inner
        if not old.users:
            bpy.data.node_groups.remove(old)
        return names
    if scene.compositing_node_group is not None:
        bpy.data.node_groups.remove(inner)
        raise ValueError("场景里已有别的合成节点；摄影台要排在最前面，请先去掉它们，再架摄影台，最后加别的")
    tree = scene.compositing_node_group = bpy.data.node_groups.new(
        f"{NAME} · {scene.name}", "CompositorNodeTree"
    )
    tree[NAME] = True
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
    node = tree.nodes.new("CompositorNodeGroup")
    node.node_tree = inner
    node[NAME] = True
    out = tree.nodes.new("NodeGroupOutput")
    tree.links.new(node.outputs[0], out.inputs[0])
    return names


def remove(scene):
    node, layer = node_of(scene), scene.view_layers[0]
    cel_nodes.drop_passes(layer)
    if node is None:
        return False
    tree, inner = scene.compositing_node_group, node.node_tree
    from . import photo  # it takes its film from here

    photo.remove(scene)  # what is laid over the stand has nothing to lie on without it
    pencil_paint.remove(scene)
    scene.compositing_node_group = None
    for group in (tree, inner):
        if not group.users:
            bpy.data.node_groups.remove(group)
    return True
