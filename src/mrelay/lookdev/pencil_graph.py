# SPDX-License-Identifier: GPL-3.0-only
"""Short hands for building the Geometry Nodes that find lines and draw them."""

from __future__ import annotations

import bpy

RELATIVE = 480.0  # widths are pixels of a picture this high, as with Relative in Pencil+


def _on(sockets):
    return [s for s in sockets if s.enabled]


class Graph:
    def __init__(self, name):
        self.tree = bpy.data.node_groups.new(name, "GeometryNodeTree")

    def node(self, kind, values=None, out=0, **props):
        """A node with its settings and inputs; `out` names the output wanted, None gives the node."""
        node = self.tree.nodes.new(kind)
        for name, value in props.items():
            setattr(node, name, value)
        for key, value in (values or {}).items():
            self.put(node.inputs[key], value)
        return node if out is None else node.outputs[out]

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def typed(self, kind, values, out=0, **props):
        """As `node`, for nodes that hold a set of sockets per type: numbers count the ones in use."""
        node = self.node(kind, None, None, **props)
        sockets = _on(node.inputs)
        for key, value in values.items():
            self.put(
                sockets[key] if isinstance(key, int) else next(s for s in sockets if s.name == key), value
            )
        return node if out is None else _on(node.outputs)[out]

    def nest(self, name, build, *geometry):
        """Runs `build(graph, *geometry)` in a group of its own, and gives what comes out.

        Every change makes Blender look at the whole tree again: ten small ones are built faster than one.
        """
        inner = Graph(name)
        for k in range(len(geometry)):
            inner.tree.interface.new_socket(f"{k}", in_out="INPUT", socket_type="NodeSocketGeometry")
        into = inner.node("NodeGroupInput", None, None).outputs
        out = build(inner, *[into[k] for k in range(len(geometry))])
        out = out if isinstance(out, tuple) else (out,)
        for k in range(len(out)):
            inner.tree.interface.new_socket(f"{k}", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        inner.node("NodeGroupOutput", dict(enumerate(out)), None)
        node = self.node("GeometryNodeGroup", dict(enumerate(geometry)), None, node_tree=inner.tree)
        return node.outputs[0] if len(out) == 1 else tuple(node.outputs[k] for k in range(len(out)))

    def math(self, how, *values):
        return self.node("ShaderNodeMath", dict(enumerate(values)), operation=how)

    def vec(self, how, a, b=None):
        node = self.node("ShaderNodeVectorMath", {0: a}, None, operation=how)
        if b is not None:
            self.put(node.inputs["Scale" if how == "SCALE" else 1], b)
        return node.outputs["Value" if how in ("LENGTH", "DISTANCE", "DOT_PRODUCT") else 0]

    def add(self, *values):
        total = values[0]
        for value in values[1:]:
            total = self.math("ADD", total, value)
        return total

    def times(self, *values):
        total = values[0]
        for value in values[1:]:
            total = self.math("MULTIPLY", total, value)
        return total

    # Tests are numbers, 0 or 1, so they can be stored, blurred and counted.
    def more(self, a, b):
        return self.math("GREATER_THAN", a, b)

    def less(self, a, b):
        return self.math("LESS_THAN", a, b)

    def no(self, test):
        return self.math("SUBTRACT", 1.0, test)

    def same(self, a, b, within=0.5):
        return self.math("COMPARE", a, b, within)

    def either(self, test, no, yes, kind="FLOAT"):
        node = self.node("ShaderNodeMix", {0: test}, None, data_type=kind, clamp_factor=True)
        first = [s for s in node.inputs if s.enabled and s.name in ("A", "B")]
        self.put(first[0], no)
        self.put(first[1], yes)
        return next(s for s in node.outputs if s.enabled)

    def between(self, value, low, high):
        """0 at low, 1 at high, straight in between."""
        return self.node("ShaderNodeMapRange", {0: value, 1: low, 2: high}, clamp=True)

    def xyz(self, x=0.0, y=0.0, z=0.0):
        return self.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z})

    def parts(self, value):
        return self.node("ShaderNodeSeparateXYZ", {0: value}, None).outputs

    def each(self, value, domain="CURVE", kind="FLOAT"):
        return self.typed("GeometryNodeFieldOnDomain", {0: value}, domain=domain, data_type=kind)

    def at(self, value, index, kind="FLOAT", domain="POINT"):
        """The value another element has."""
        return self.typed(
            "GeometryNodeFieldAtIndex", {"Value": value, "Index": index}, domain=domain, data_type=kind
        )

    def range(self, value, group):
        """The least and the greatest of a group."""
        node = self.typed("GeometryNodeFieldMinAndMax", {0: value, "Group ID": group}, None)
        return _on(node.outputs)[0], _on(node.outputs)[1]

    def count(self, value, group, kind="FLOAT"):
        """The running sum in a group up to and with an element, and the sum of the whole group."""
        node = self.typed(
            "GeometryNodeAccumulateField", {0: value, "Group ID": group}, None, data_type=kind, domain="POINT"
        )
        return _on(node.outputs)[0], _on(node.outputs)[2]

    def blur(self, value, turns, weight=1.0, kind="FLOAT"):
        values = {"Value": value, "Iterations": turns, "Weight": weight}
        return self.typed("GeometryNodeBlurAttribute", values, data_type=kind)

    def random(self, low, high, seed, who=None):
        values = {"Min": low, "Max": high, "Seed": seed} | ({} if who is None else {"ID": who})
        return self.typed("FunctionNodeRandomValue", values, data_type="FLOAT")

    def store(self, geometry, name, value, domain="POINT", kind="FLOAT"):
        values = {"Geometry": geometry, "Name": name, "Value": value}
        return self.typed("GeometryNodeStoreNamedAttribute", values, domain=domain, data_type=kind)

    def named(self, name, kind="FLOAT"):
        return self.typed("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=kind)

    def move(self, geometry, position):
        return self.node("GeometryNodeSetPosition", {0: geometry, "Position": position})

    def drop(self, geometry, test, domain="POINT"):
        return self.node("GeometryNodeDeleteGeometry", {0: geometry, 1: self.more(test, 0.5)}, domain=domain)

    def part(self, geometry, test, domain):
        """What passes the test and what does not."""
        node = self.node(
            "GeometryNodeSeparateGeometry", {0: geometry, 1: self.more(test, 0.5)}, None, domain=domain
        )
        return node.outputs[0], node.outputs[1]

    def join(self, pieces):
        node = self.node("GeometryNodeJoinGeometry", None, None)
        for piece in reversed(pieces):  # the last link comes first
            self.tree.links.new(piece, node.inputs[0])
        return node.outputs[0]

    def curve(self, value, points, handles="AUTO"):
        """A value through a curve drawn as (x, y) points."""
        node = self.node("ShaderNodeFloatCurve", {"Value": value}, None)
        line = node.mapping.curves[0]
        line.points[0].location, line.points[-1].location = points[0], points[-1]
        for at in points[1:-1]:
            line.points.new(*at)
        for point in line.points:
            point.handle_type = handles
        node.mapping.update()
        return node.outputs[0]

    def regroup(self, ways, group, order):
        """Points into curves again: those with one number make a curve, in this order."""
        points = self.node("GeometryNodeCurveToPoints", {0: ways}, mode="EVALUATED")
        return self.node("GeometryNodePointsToCurves", {0: points, "Curve Group ID": group, "Weight": order})

    def whole(self, a, b):
        """a * 4096 + b in whole numbers: a float would forget the last digits of a long scene."""
        return self.node("FunctionNodeIntegerMath", {0: a, 1: 4096, 2: b}, operation="MULTIPLY_ADD")


class Eye:
    """The camera, and the way between the world and the picture.

    In the picture a point is (right, up) in pixels from its middle, with its depth kept beside it.
    """

    def __init__(self, g, camera):
        self.g = g
        place = g.node("GeometryNodeObjectInfo", {0: camera}, None, transform_space="ORIGINAL")
        self.matrix, self.place = place.outputs["Transform"], place.outputs["Location"]
        self.inverse = g.node("FunctionNodeInvertMatrix", {0: self.matrix})
        lens = g.node("GeometryNodeCameraInfo", {0: camera}, None).outputs
        self.near, self.flat = lens["Clip Start"], lens["Is Orthographic"]
        self.lens = lens["Projection Matrix"]
        high = g.node("FunctionNodeSeparateMatrix", {0: self.lens}, "Column 2 Row 2")
        self.scale = g.math("MULTIPLY", high, RELATIVE / 2)  # pixels to a unit, one unit away
        self.back = self.turn((0.0, 0.0, 1.0))

    def turn(self, way):
        return self.g.node("FunctionNodeTransformDirection", {0: way, 1: self.matrix})

    def to_eye(self, place):
        """The way from a point to the eye."""
        g = self.g
        way = g.vec("NORMALIZE", g.vec("SUBTRACT", self.place, place))
        return g.either(self.flat, way, self.back, "VECTOR")

    def seen(self, place):
        """(picture, depth) of a point in the world."""
        g = self.g
        parts = g.parts(g.node("FunctionNodeTransformPoint", {0: place, 1: self.inverse}))
        depth = g.math("MULTIPLY", parts[2], -1.0)
        size = g.math("DIVIDE", self.scale, g.either(self.flat, g.math("MAXIMUM", depth, 1e-6), 1.0))
        return g.xyz(g.times(parts[0], size), g.times(parts[1], size)), depth

    def pixel(self, depth):
        """How large a pixel is in the world at this depth."""
        g = self.g
        return g.math("DIVIDE", g.either(self.flat, depth, 1.0), self.scale)

    def world(self, picture, depth):
        g = self.g
        parts, pixel = g.parts(picture), self.pixel(depth)
        local = g.xyz(g.times(parts[0], pixel), g.times(parts[1], pixel), g.math("MULTIPLY", depth, -1.0))
        return g.node("FunctionNodeTransformPoint", {0: local, 1: self.matrix})

    # Between two points of an edge the inverse of the depth runs straight in the picture, the depth does not.
    def keep(self, depth):
        g = self.g
        return g.either(self.flat, g.math("DIVIDE", 1.0, g.math("MAXIMUM", depth, 1e-6)), depth)

    def depth(self, name="deep"):
        g, kept = self.g, self.g.named(name)
        return g.either(self.flat, g.math("DIVIDE", 1.0, g.math("MAXIMUM", kept, 1e-9)), kept)
