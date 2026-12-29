# SPDX-License-Identifier: GPL-3.0-only
"""The whole picture as watercolour or gouache, in the compositor.

Watercolour is taken apart as in the public papers (Bousseau et al. 2006; Montesdeoca et al. 2016 and 2017):
paint of uneven strength, edges where pigment gathers, colours that run into each other, a tremor in the
shapes, and paper whose hollows hold more pigment. Pigment is Bousseau's formula, C(1 - (1 - C)(d - 1)). The
nodes are written here. Gouache is opaque: dry brush marks and a little paper, no running colours.
"""

from __future__ import annotations

import math

import bpy

from . import toon_nodes

NAME = "MRelay · 画纸"
HIGH = 480.0  # sizes are pixels of a picture this high, as line widths are
STYLES = {
    "水彩": {
        "tremor": 2.2,
        "bleed": 7.0,
        "edge": 2.4,
        "uneven": 0.6,
        "grain": 0.5,
        "dilute": 0.28,
        "pure": 0.35,
        "dry": 0.0,
        "smear": 0.0,
    },
    "水粉": {
        "tremor": 0.8,
        "bleed": 0.0,
        "edge": 0.25,
        "uneven": 0.18,
        "grain": 0.1,
        "dilute": 0.03,
        "pure": 0.0,
        "dry": 0.09,
        "smear": 1.3,
    },
}
PAPER = (0.94, 0.91, 0.85)


class _Frame(toon_nodes._Tree):
    """Nodes over the picture; places are in pixels of a picture 480 high."""

    def __init__(self, tree, image, high):
        super().__init__(tree)
        place = self.node("CompositorNodeImageCoordinates", {"Image": image}).outputs["Pixel"]
        self.place, self.unit = self.vec("SCALE", place, HIGH / high), high / HIGH

    def noise(self, size, detail=2.0, seed=0.0, stretch=(1.0, 1.0), turn=0.0):
        """turn: the direction stretched marks run in."""
        at = self.place
        if turn:
            c, s = math.cos(turn), math.sin(turn)
            ways = {0: self.vec("DOT_PRODUCT", at, (c, s, 0.0)), 1: self.vec("DOT_PRODUCT", at, (-s, c, 0.0))}
            at = self.node("ShaderNodeCombineXYZ", ways).outputs[0]
        at = self.vec("MULTIPLY", at, (1.0 / size / stretch[0], 1.0 / size / stretch[1], 0.0))
        at = self.vec("ADD", at, (seed * 13.7, seed * 7.3, seed))
        return self.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0, "Detail": detail}).outputs[0]

    def around(self, value):
        """Noise from about -1 to 1."""
        return self.math("MULTIPLY", self.math("SUBTRACT", value, 0.5), 3.0)

    def blur(self, image, size):
        size *= self.unit
        return self.node("CompositorNodeBlur", {"Image": image, "Size": (size, size)}).outputs[0]

    def shift(self, image, x, y):
        by = self.node("ShaderNodeCombineXYZ", {0: x, 1: y}).outputs[0]
        by = self.vec("SCALE", by, self.unit)
        return self.node(
            "CompositorNodeDisplace",
            {"Image": image, "Displacement": by, "Extension X": "Extend", "Extension Y": "Extend"},
        ).outputs[0]

    def pigment(self, color, density):
        """Paint laid on more (above 1) or less thickly than the colour says."""
        less = self.vec("SUBTRACT", (1.0, 1.0, 1.0), color)
        less = self.vec("SCALE", less, self.math("SUBTRACT", density, 1.0))
        return self.vec("MULTIPLY", color, self.vec("SUBTRACT", (1.0, 1.0, 1.0), less))


def _paint(t, image, v):
    white = (1.0, 1.0, 1.0)
    if v["tremor"] > 0:  # the hand, and the paper that leads the brush astray
        slow = [t.math("MULTIPLY", t.around(t.noise(26.0, 2.0, 1.0 + k)), v["tremor"]) for k in range(2)]
        fine = [
            t.math("MULTIPLY", t.around(t.noise(3.0, 1.0, 5.0 + k)), v["tremor"] * 0.22) for k in range(2)
        ]
        image = t.shift(image, *(t.math("ADD", a, b) for a, b in zip(slow, fine, strict=True)))
    if v["bleed"] > 0:  # here and there the paper was still wet
        wet = t.step(t.noise(75.0, 2.0, 9.0), 0.5, 0.62)
        run = t.blur(image, v["bleed"])
        swirl = [t.math("MULTIPLY", t.around(t.noise(14.0, 3.0, 11.0 + k)), v["bleed"]) for k in range(2)]
        run = t.shift(run, *swirl)
        image = t.mix(t.math("MULTIPLY", wet, 0.85), image, run)
    if v["smear"] > 0:  # small specks run together into strokes that follow the shapes
        size = v["smear"] * t.unit
        image = t.node(
            "CompositorNodeKuwahara", {"Image": image, "Size": size, "Type": "Anisotropic"}
        ).outputs[0]
    color = image
    if v["dry"] > 0:  # bristles: long marks, each a little lighter or darker than the next
        # Not all one way: here the wrist turned to the left, there to the right.
        side = t.step(t.noise(60.0, 1.0, 14.0), 0.46, 0.54)
        left, right = (t.noise(2.0, 2.0, 15.0 + k, (7.0, 1.0), turn) for k, turn in enumerate((0.7, -0.35)))
        marks = t.math(
            "ADD", t.math("MULTIPLY", left, side), t.math("MULTIPLY", right, t.math("SUBTRACT", 1.0, side))
        )
        patch = t.noise(30.0, 1.0, 16.0)
        marks = t.math("MULTIPLY", t.around(marks), t.step(patch, 0.35, 0.7))
        color = t.vec("SCALE", color, t.math("MULTIPLY_ADD", marks, v["dry"], 1.0))
    if v["pure"] > 0:  # thin paint over white paper is purer than the same colour mixed with white
        grey = t.node("CompositorNodeRGBToBW", {0: color}).outputs[0]
        grey = t.node("ShaderNodeCombineXYZ", {0: grey, 1: grey, 2: grey}).outputs[0]
        more = t.vec("SCALE", t.vec("SUBTRACT", color, grey), v["pure"])
        color = t.vec("MAXIMUM", t.vec("ADD", color, more), (0.0, 0.0, 0.0))
    if v["dilute"] > 0:  # more water: the paper shows through
        water = t.math("MULTIPLY_ADD", t.around(t.noise(110.0, 2.0, 19.0)), 0.5, 1.0)
        water = t.math("MULTIPLY", water, v["dilute"], clamp=True)
        color = t.vec("ADD", color, t.vec("SCALE", t.vec("SUBTRACT", white, color), water))
    density = 1.0
    if v["uneven"] > 0:
        cloud = t.math(
            "ADD",
            t.around(t.noise(48.0, 4.0, 21.0)),
            t.math("MULTIPLY", t.around(t.noise(9.0, 2.0, 23.0)), 0.3),
        )
        density = t.math("MULTIPLY_ADD", cloud, v["uneven"], 1.0)
    if v["edge"] > 0:  # pigment is carried to the rim of the wet patch: the darker side of every edge
        grey = t.node("CompositorNodeRGBToBW", {0: color}).outputs[0]
        rim = t.math("SUBTRACT", t.blur(grey, 3.5), t.blur(grey, 0.7))
        rim = t.math("MINIMUM", t.math("MAXIMUM", rim, 0.0), 0.1)
        density = t.math("ADD", density, t.math("MULTIPLY", rim, v["edge"] * 5.0))
    rough = t.math(
        "ADD",
        t.math("MULTIPLY", t.noise(2.4, 3.0, 31.0), 0.65),
        t.math("MULTIPLY", t.noise(6.0, 2.0, 33.0), 0.35),
    )
    rough = t.around(rough)
    if v["grain"] > 0:
        density = t.math("ADD", density, t.math("MULTIPLY", rough, v["grain"]))
    color = t.pigment(color, density)
    paper = t.vec("SCALE", PAPER, t.math("MULTIPLY_ADD", rough, 0.05 * v["paper"], 1.0))
    paper = t.vec("ADD", t.vec("SCALE", paper, v["paper"]), t.vec("SCALE", white, 1.0 - v["paper"]))
    color = t.vec("MULTIPLY", color, paper)
    if v["border"] > 0:
        color = _border(t, color, paper, v["border"])
    return color


def _border(t, color, paper, wide):
    """Paint that stops short of the edge of the sheet, with a brushed rim."""
    size = t.node("CompositorNodeImageInfo", {0: color}).outputs["Dimensions"]
    size = t.vec("SCALE", size, 1.0 / t.unit)
    far = t.node("ShaderNodeSeparateXYZ", {0: t.vec("SUBTRACT", size, t.place)}).outputs
    near = t.node("ShaderNodeSeparateXYZ", {0: t.place}).outputs
    inside = t.math("MINIMUM", t.math("MINIMUM", near[0], near[1]), t.math("MINIMUM", far[0], far[1]))
    inside = t.math("ADD", inside, t.math("MULTIPLY", t.around(t.noise(22.0, 4.0, 41.0)), wide * 0.35))
    return t.mix(t.step(inside, wide - 1.2, wide + 1.2), paper, color)


def group(v, high):
    tree = bpy.data.node_groups.new(NAME, "CompositorNodeTree")
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "INPUT")
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
    image = tree.nodes.new("NodeGroupInput").outputs[0]
    t = _Frame(tree, image, high)
    paint = _paint(t, image, v)
    t.node("NodeGroupOutput", {0: t.mix(v["amount"], image, paint)})
    return tree


def _node(tree):
    return next((n for n in tree.nodes if n.type == "GROUP" and n.get(NAME)), None) if tree else None


WAS = NAME + "_was"  # on the paper: whether the scene was composited before


def _untouched(scene, tree, paper):
    """The compositing `lay` made: the picture goes through the paper to the output, and that is all."""
    others = {n.type: n for n in tree.nodes if n != paper}
    if not tree.get(NAME) or len(tree.nodes) != 3 or set(others) != {"R_LAYERS", "GROUP_OUTPUT"}:
        return False
    layers = others["R_LAYERS"]
    if layers.scene != scene or layers.layer != scene.view_layers[0].name:
        return False
    if any(n.mute for n in tree.nodes) or any(link.is_muted for link in tree.links):
        return False
    made = {(layers.outputs["Image"], paper.inputs[0]), (paper.outputs[0], others["GROUP_OUTPUT"].inputs[0])}
    return {(link.from_socket, link.to_socket) for link in tree.links} == made


def remove(scene):
    """Takes the paper out and leaves the rest of the compositing as it was."""
    tree = scene.compositing_node_group
    node = _node(tree)
    if node is None:
        return False
    inner = node.node_tree
    if not node.get(WAS, True):
        scene.render.use_compositing = False
    if _untouched(scene, tree, node):  # there was no compositing before
        scene.compositing_node_group = None
        if not tree.users:
            bpy.data.node_groups.remove(tree)
    else:
        sources = [link.from_socket for link in node.inputs[0].links]  # none if it was taken out of use
        targets = [link.to_socket for link in node.outputs[0].links]
        for source in sources:
            for target in targets:
                tree.links.new(source, target)
        tree.nodes.remove(node)
        if NAME in tree:  # somebody has built on it: theirs from now on
            del tree[NAME]
    if not inner.users:
        bpy.data.node_groups.remove(inner)
    return True


def lay(scene, v):
    """Puts the paper last, after whatever the scene composites already."""
    remove(scene)
    render = scene.render
    tree = scene.compositing_node_group
    if tree is None:
        tree = scene.compositing_node_group = bpy.data.node_groups.new(
            f"{NAME} · {scene.name}", "CompositorNodeTree"
        )
        tree[NAME] = True
        toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
        t = toon_nodes._Tree(tree)
        layers = t.node("CompositorNodeRLayers")
        layers.scene = scene
        t.node("NodeGroupOutput", {0: layers.outputs["Image"]})
    out = next((n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
    if out is None or not out.inputs or not out.inputs[0].is_linked:
        raise ValueError("合成器节点没有接到输出，接好以后再上画纸")
    source = out.inputs[0].links[0].from_socket
    node = tree.nodes.new("CompositorNodeGroup")
    node.node_tree = group(v, render.resolution_y * render.resolution_percentage / 100)
    node[NAME], node[WAS] = True, render.use_compositing
    render.use_compositing = True
    tree.links.new(source, node.inputs[0])
    tree.links.new(node.outputs[0], out.inputs[0])
