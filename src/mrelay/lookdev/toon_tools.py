# SPDX-License-Identifier: GPL-3.0-only
"""Node groups for drawing with numbers: distance shapes, OKLab ramp, hexagons, twirl, water, curvature.

Goo Engine has these as nodes of its own; here they are plain Blender nodes, drawn from the code in goo/.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import bpy

from . import shader_lang, shader_nodes, toon_nodes

VERSION = 2
_CODE = Path(__file__).parent / "goo"
_MIXES = ("union", "intersect", "diff")
AXES = ("xyz", "xzy", "yxz", "yzx", "zxy", "zyx")
LABELS = {
    "shape": "形状",
    "combine": "形状运算",
    "move": "坐标变换",
    "noise": "形状噪声",
    "ramp": "OKLab 色带",
    "hexagon": "六边形",
    "twirl": "旋涡",
    "water": "水波",
    "curvature": "曲率",
}
MODES = {
    "shape": [
        "circle",
        "line",
        "corner",
        "rectangle",
        "rhombus",
        "star",
        "triangle",
        "hexagon",
        "pentagon",
        "pie",
        "arc",
        "bezier",
        "uneven_capsule",
        "point_triangle",
        "trapezoid",
        "moon",
        "vesica",
        "rounded_x",
        "cross",
        "heart",
        "horseshoe",
        "parabola",
        "parabola_segment",
        "ellipse",
        "isosceles",
        "round_joint",
        "flat_joint",
        "quad",
        "sphere",
        "box",
        "torus",
        "cone",
        "point_cone",
        "cylinder",
        "point_cylinder",
        "capsule",
        "octahedron",
        "hex_prism",
        "hex_prism_incircle",
        "solid_angle",
        "pyramid",
        "plane",
        "disc",
        "ring",
    ],
    "combine": [
        *(m + how for how in ("", "_smooth", "_chamfer", "_round", "_columns", "_stairs") for m in _MIXES),
        *[
            "dilate",
            "onion",
            "annular",
            "blend",
            "invert",
            "flatten",
            "mask",
            "pulse",
            "pipe",
            "engrave",
            "groove",
            "tongue",
            "divide",
            "exclusion",
        ],
    ],
    "move": [
        "extrude",
        "spin",
        "twist",
        "bend",
        "repeat",
        "repeat_inf",
        "repeat_inf_mirror",
        "rotate",
        "reflect",
        "mirror",
        "polar",
        "swizzle",
        "grid",
        "random_uv_rotate",
        "random_uv_flip",
        "tileset",
        "octant",
        "map_uv",
        "map_11",
        "map_05",
        "uv_rotate",
        "uv_scale",
        "swirl",
        "radial_shear",
        "pinch_inflate",
    ],
    "noise": ["fractal"],
    "ramp": ["linear", "ease", "constant"],
    "hexagon": ["hex", "sdf", "dot"],
    "twirl": ["twirl"],
    "water": ["drops", "ripples", "flow", "caustic", "distort"],
    "curvature": ["four", "eight"],
}
_SOLID = MODES["shape"][MODES["shape"].index("sphere") :]
# Input of the code: (name of the socket, what it starts at).
_SHAPE = {
    "co": ("Vector", None),
    "size": ("Size", 1.0),
    "radius": ("Radius", 0.5),
    "v1": ("Width", 1.0),
    "v2": ("Depth", 1.0),
    "v3": ("Height", 1.0),
    "v4": ("Value", 0.5),
    "p1": ("Point A", (-0.4, -0.3, 0.0)),
    "p2": ("Point B", (0.4, -0.3, 0.0)),
    "p3": ("Point C", (0.2, 0.4, 0.0)),
    "p4": ("Point D", (-0.3, 0.3, 0.0)),
    "a1": ("Angle", math.radians(45.0)),
    "roundness": ("Roundness", 0.0),
    "lw": ("Line Width", 0.0),
}
_TWO_RADII = {"radius": ("Radius A", 0.4), "v1": ("Radius B", 0.2)}
_COMBINE = {
    "a": ("Distance A", 0.5),
    "b": ("Distance B", 0.5),
    "v": ("Radius", 0.1),
    "v2": ("Count", 3.0),
}
_MOVE = {
    "p": ("Vector", None),
    "p2": ("Center", (0.0, 0.0, 0.0)),
    "p3": ("Offset", (0.0, 0.0, 0.0)),
    "scale": ("Scale", 1.0),
    "v": ("Strength", 1.0),
    "v2": ("Radius", 1.0),
    "angle": ("Angle", 0.0),
    "n": ("Columns", 4.0),
    "n2": ("Rows", 4.0),
}
_SPACED = {"p2": ("Spacing", (1.0, 1.0, 1.0)), "p3": ("Count", (2.0, 2.0, 2.0))}
_UV_RANDOM = {"p2": ("Cell", (0.0, 0.0, 0.0))}
_OWN = {  # what one mode calls its inputs instead
    "star": {"v1": ("Sides", 5.0), "v2": ("Inset", 0.5), "v3": ("Inradius", 0.0)},
    "horseshoe": {"v1": ("Overshoot", 0.3)},
    "parabola": {"v1": ("K", 1.0)},
    "bezier": {"p2": ("Control Point", (0.0, 0.5, 0.0)), "p3": ("Point B", (0.4, -0.3, 0.0))},
    "trapezoid": {"v1": ("Width A", 0.8), "v3": ("Width B", 0.4)},
    "uneven_capsule": _TWO_RADII,
    "point_cone": _TWO_RADII,
    "point_cylinder": {"radius": ("Radius", 0.2)},
    "capsule": {"radius": ("Radius", 0.2)},
    "torus": _TWO_RADII,
    "moon": {"radius": ("Radius A", 0.5), "v1": ("Radius B", 0.4), "v2": ("Distance", 0.25)},
    "vesica": {"v1": ("Distance", 0.25)},
    "plane": {"v1": ("Distance", 0.0), "p1": ("Normal", (0.0, 0.0, 1.0))},
    "blend": {"v": ("Factor", 0.5)},
    "mask": {"v": ("Feather", 0.02), "v2": ("Expand", 0.0)},
    "flatten": {"v": ("Min", 0.0), "v2": ("Max", 1.0)},
    "pulse": {"a": ("Value", 0.5), "v": ("Center", 0.5), "v2": ("Width", 0.2)},
    "divide": {"v": ("Gap A", 0.05), "v2": ("Gap B", 0.05)},
    "exclusion": {"v": ("Gap A", 0.05), "v2": ("Gap B", 0.05)},
    "groove": {"v": ("Size", 0.1), "v2": ("Gap", 0.05)},
    "tongue": {"v": ("Size", 0.1), "v2": ("Gap", 0.05)},
    "extrude": {"p2": ("Size", (0.0, 0.0, 0.5))},
    "grid": {"p2": ("Scale", (4.0, 4.0, 4.0))},
    "repeat": _SPACED,
    "repeat_inf": _SPACED,
    "repeat_inf_mirror": _SPACED,
    "mirror": _SPACED,
    "reflect": {"v": ("Offset", 0.0), "p2": ("Normal", (1.0, 0.0, 0.0))},
    "polar": {"v": ("Count", 6.0)},
    "spin": {"v": ("Offset", 0.5)},
    "octant": {"v": ("Offset", 0.0)},
    "tileset": {"v": ("Index", 0.0), "v2": ("Padding", 0.0)},
    "random_uv_rotate": _UV_RANDOM,
    "random_uv_flip": _UV_RANDOM,
    "uv_rotate": {"p2": ("Center", (0.5, 0.5, 0.0))},
}
_RENAMED = {
    **{f"shape {m}": f"node_sdf_prim_{'3' if m in _SOLID else '2'}d_{m}" for m in MODES["shape"]},
    "shape ring": "node_sdf_prim_3d_circle",
}
MASKS = ("shape", "combine", "noise", "hexagon", "water", "curvature")  # what can say where, from 0 to 1


@cache
def _program(*files):
    return shader_lang.parse("\n".join((_CODE / f"{f}.glsl").read_text("utf-8") for f in files), "glsl")


def _trim(group):
    """Takes out what leads nowhere: nodes, then inputs, then outputs that never change."""
    end = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
    begin = next(n for n in group.nodes if n.type == "GROUP_INPUT")
    feeds = {}
    for link in group.links:
        feeds.setdefault(link.to_node, []).append(link)
    used, todo, taken, given = {end}, [end], set(), set()
    while todo:
        node = todo.pop()
        for link in feeds.get(node, ()):
            if link.from_node == begin:
                taken.add(link.from_socket.name)
            if node == end:
                given.add(link.to_socket.name)
            if link.from_node not in used:
                used.add(link.from_node)
                todo.append(link.from_node)
    for node in list(group.nodes):
        if node not in used and node != begin:
            group.nodes.remove(node)
    for item in list(group.interface.items_tree):
        if item.name not in (taken if item.in_out == "INPUT" else given):
            group.interface.remove(item)


def _coded(group, mode, files, entry, inputs, outputs, fixed):
    """inputs: name in the code -> (socket, start); outputs: name in the code -> (socket, kind)."""
    program = _program(*files)
    fn = program.entry(entry)
    sizes = {p.name: p.size for p in fn.params}
    # The code has one parameter for many uses: a name two of them share stays with the one this mode names.
    own = _OWN.get(mode, {})
    labels = {label for label, _ in own.values()}
    inputs = {k: v if k in own or v[0] not in labels else (f"{v[0]} {k}", v[1]) for k, v in inputs.items()}
    for key, (label, start) in inputs.items():
        kind = "Float" if sizes[key] == 1 else "Vector"
        toon_nodes._socket(group, label, f"NodeSocket{kind}", default=start)
    for label, kind in outputs.values():
        toon_nodes._socket(group, label, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(group)
    begin, end = t.node("NodeGroupInput").outputs, t.node("NodeGroupOutput")
    given = {key: begin[label] for key, (label, _) in inputs.items()}
    # An output the code leaves alone in this mode stays at nothing, and _trim takes it out.
    given |= {key: (0.0,) * sizes[key] for key in outputs}
    out = shader_nodes.draw(t, program, entry, **given, **fixed)
    for key, (label, _) in outputs.items():
        value = out[key][0] if sizes[key] == 4 else out[key]
        if isinstance(value, bpy.types.NodeSocket):
            t.put(end.inputs[label], value)


def _ramp(group, mode, stops):
    how = MODES["ramp"].index(mode)
    t = toon_nodes._Tree(group)
    toon_nodes._socket(group, "Fac", "NodeSocketFloat", default=0.5)
    for k in range(stops):
        shade = 0.05 + 0.9 * k / (stops - 1)
        toon_nodes._socket(group, f"Color {k + 1}", "NodeSocketColor", default=(shade, shade, shade, 1.0))
        toon_nodes._socket(group, f"Position {k + 1}", "NodeSocketFloat", default=k / (stops - 1))
    toon_nodes._socket(group, "Color", "NodeSocketColor", "OUTPUT")
    takes = "".join(f", vec3 c{k}, float p{k}" for k in range(stops))
    body = "".join(
        f"  c = mix(c, to_lab(to_rec709(c{k}, r, g, b)), along(fac, p{k - 1}, p{k}, {how}));\n"
        for k in range(1, stops)
    )
    code = (
        f"vec3 ramp(float fac, vec3 r, vec3 g, vec3 b{takes})\n"
        f"{{\n  vec3 c = to_lab(to_rec709(c0, r, g, b));\n{body}"
        "  return from_rec709(from_lab(c), r, g, b);\n}\n"
    )
    code = "\n".join((_CODE / f"{f}.glsl").read_text("utf-8") for f in ("common", "extra")) + code
    begin, end = t.node("NodeGroupInput").outputs, t.node("NodeGroupOutput")
    given = {
        f"{a}{k}": begin[f"{b} {k + 1}"] for a, b in (("c", "Color"), ("p", "Position")) for k in range(stops)
    }
    # Kept as colours, so Blender turns them itself when the file changes its working space.
    for k, name in enumerate("rgb"):
        light = t.node("ShaderNodeRGB")
        light.outputs[0].default_value = toon_nodes.scene_color([float(k == n) for n in range(3)])
        given[name] = light.outputs[0]
    t.put(end.inputs[0], shader_nodes.draw(t, code, "ramp", fac=begin["Fac"], **given)["Result"])


def _curvature(group, mode):
    """How high the surface lies a step to every side: above is a hollow, below an edge.

    A step into a wall is caught by a ray sideways; the height by one from above.
    """
    t = toon_nodes._Tree(group)
    toon_nodes._socket(group, "Distance", "NodeSocketFloat", default=0.05, low=0.0, high=100.0)
    toon_nodes._socket(group, "Strength", "NodeSocketFloat", default=3.0, low=0.0, high=100.0)
    toon_nodes._socket(group, "Normal", "NodeSocketVector")
    group.interface.items_tree["Normal"].hide_value = True
    for name in ("Curvature", "Convex", "Concave", "Rim"):
        toon_nodes._socket(group, name, "NodeSocketFloat", "OUTPUT")
    begin, end = t.node("NodeGroupInput").outputs, t.node("NodeGroupOutput")
    place = t.node("ShaderNodeNewGeometry").outputs
    # An input left alone reads as nothing: the surface's own normal then.
    empty = t.math("LESS_THAN", t.vec("LENGTH", begin["Normal"]), 0.5)
    normal = t.vec("NORMALIZE", t.either(empty, begin["Normal"], place["Normal"]))
    step = t.math("MAXIMUM", begin["Distance"], 1e-5)
    side = shader_nodes.draw(
        t,
        """vec3 side(vec3 n) {
          return normalize(cross(abs(n.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), n));
        }""",
        n=normal,
    )["Result"]
    other = t.vec("CROSS_PRODUCT", normal, side)
    down = t.vec("SCALE", normal, -1.0)
    raised = t.vec("ADD", place["Position"], t.vec("SCALE", normal, step))
    low = t.vec("ADD", place["Position"], t.vec("SCALE", normal, t.math("MULTIPLY", step, 0.1)))
    # EEVEE sees nothing outside the picture. How far is that at this depth? The place across the picture and
    # the place in front of the camera give half its width. Nothing there counts as level ground.
    window = t.vec("SUBTRACT", t.node("ShaderNodeTexCoord").outputs["Window"], (0.5, 0.5, 0.0))
    seen = t.node("ShaderNodeVectorTransform", {0: place["Position"]}, vector_type="POINT")
    seen.convert_from, seen.convert_to = "WORLD", "CAMERA"
    framed = shader_nodes.draw(
        t,
        """float framed(vec3 seen, vec3 window, float reach) {
          vec2 part = abs(window.xy) * 2.0;
          vec2 room = abs(seen.xy) / max(part, vec2(0.0001)) - abs(seen.xy);
          return max(step(reach, room.x), step(part.x, 0.5)) * max(step(reach, room.y), step(part.y, 0.5));
        }""",
        seen=seen.outputs[0],
        window=window,
        reach=t.math("MULTIPLY", step, 1.1),
    )["Result"]
    count = 4 if mode == "four" else 8
    height = missed = None
    for k in range(count):
        turn = math.tau * k / count
        toward = t.vec("ADD", t.vec("SCALE", side, math.cos(turn)), t.vec("SCALE", other, math.sin(turn)))
        wall = t.node("ShaderNodeRaycast", {"Position": low, "Direction": toward, "Length": step}).outputs
        over = t.vec("ADD", raised, t.vec("SCALE", toward, step))
        floor = t.node(
            "ShaderNodeRaycast",
            {"Position": over, "Direction": down, "Length": t.math("MULTIPLY", step, 2.0)},
        ).outputs
        # Both in steps: 1 is a wall right here, 0 level ground, -1 nothing at all.
        up = t.math("SUBTRACT", 1.0, t.math("DIVIDE", wall["Hit Distance"], step), clamp=True)
        level = t.math("SUBTRACT", 1.0, t.math("DIVIDE", floor["Hit Distance"], step))
        none = t.math("SUBTRACT", 1.0, floor["Is Hit"])
        pick = [t.node("ShaderNodeMix", data_type="FLOAT") for _ in range(2)]
        for n, values in (
            (pick[0], (none, level, t.math("MULTIPLY", framed, -1.0))),
            (pick[1], (wall["Is Hit"], pick[0].outputs[0], up)),
        ):
            for at, value in zip((0, 2, 3), values, strict=True):
                t.put(n.inputs[at], value)
        none = t.math("MULTIPLY", t.math("MULTIPLY", none, framed), t.math("SUBTRACT", 1.0, wall["Is Hit"]))
        height = pick[1].outputs[0] if height is None else t.math("ADD", height, pick[1].outputs[0])
        missed = none if missed is None else t.math("ADD", missed, none)
    bend = t.math("MULTIPLY", t.math("DIVIDE", height, float(count)), begin["Strength"])
    bend = t.math("MAXIMUM", t.math("MINIMUM", bend, 1.0), -1.0)
    t.put(end.inputs["Curvature"], bend)
    t.put(end.inputs["Convex"], t.math("MULTIPLY", bend, -1.0, clamp=True))
    t.put(end.inputs["Concave"], t.math("ADD", bend, 0.0, clamp=True))
    t.put(end.inputs["Rim"], t.math("DIVIDE", missed, float(count)))


def tool_group(kind, mode="", axis="xyz", detail=4, invert=False, stops=3):
    """The node group of one tool. What is fixed when it is made has a group of its own each."""
    if kind not in MODES:
        raise ValueError(f"没有工具 {kind}，有：{'、'.join(MODES)}")
    mode = mode or MODES[kind][0]
    if mode not in MODES[kind]:
        raise ValueError(f"{LABELS[kind]}没有 {mode}，有：{'、'.join(MODES[kind])}")
    if axis not in AXES:
        raise ValueError(f"轴向只有 {'、'.join(AXES)}")
    marks = [mode]
    marks += [axis] if kind == "move" and axis != "xyz" else []
    marks += ["竖"] if kind == "hexagon" and axis.startswith("y") else []
    marks += [f"{detail} 层"] if kind == "noise" or mode == "onion" else []
    marks += [f"{stops} 色"] if kind == "ramp" else []
    marks += ["反相"] if invert and kind in ("shape", "combine") else []
    group, new = toon_nodes._group(f"MRelay {LABELS[kind]} · {' '.join(marks)}", "ShaderNodeTree", VERSION)
    if not new:
        return group
    try:
        flip = 1.0 if invert else -1.0
        own = _OWN.get(mode, {})
        if kind == "shape":
            entry = _RENAMED[f"shape {mode}"]
            names = {**_SHAPE, **own}
            _coded(
                group,
                mode,
                ("common", "shapes"),
                entry,
                names,
                {"dist": ("Distance", "Float")},
                {"invert": flip},
            )
        elif kind == "combine":
            names = {**_COMBINE, **own}
            fixed = {"n": float(detail), "invert": flip}
            out = {"dist": ("Value" if mode in ("mask", "flatten", "pulse") else "Distance", "Float")}
            _coded(group, mode, ("common", "combine"), f"node_sdf_op_{mode}", names, out, fixed)
        elif kind == "move":
            out = {"vout": ("Vector", "Vector"), "pos": ("Position", "Vector"), "d": ("Value", "Float")}
            _coded(
                group,
                mode,
                ("common", "move"),
                f"node_sdf_vector_op_{mode}",
                {**_MOVE, **own},
                out,
                {"axis": float(AXES.index(axis))},
            )
        elif kind == "noise":
            names = {
                "pos": ("Vector", None),
                "dist_in": ("Distance", 0.0),
                "rough": ("Roughness", 0.5),
                "inflate_fac": ("Inflation", 0.1),
                "smooth_fac": ("Blend", 0.3),
            }
            out = {"dist_out": ("Distance", "Float")}
            _coded(group, mode, ("common", "noise"), "node_sdf_noise", names, out, {"detail": float(detail)})
        elif kind == "hexagon":
            names = {
                "co": ("Vector", None),
                "scale": ("Scale", 5.0),
                "size": ("Size", 1.0),
                "radius": ("Radius", 0.0 if mode == "hex" else 0.8),
                "roundness": ("Roundness", 0.0),
            }
            out = {
                "value": ("Value", "Float"),
                "cell_color": ("Color", "Color"),
                "coords": ("Hex Coords", "Vector"),
                "position": ("Position", "Vector"),
                "cell_coords": ("Cell UV", "Vector"),
                "cell": ("Cell ID", "Vector"),
            }
            fixed = {"coord_mode": 0.0, "value_mode": float(MODES[kind].index(mode))}
            fixed["direction"] = float(axis.startswith("y"))
            _coded(group, mode, ("common", "hexagon"), "node_tex_hexagon", names, out, fixed)
        elif kind == "twirl":
            names = {
                "vector": ("Vector", None),
                "center": ("Center", (0.5, 0.5, 0.0)),
                "amount": ("Amount", 5.0),
            }
            _coded(group, mode, ("twirl",), "node_twirl", names, {"result": ("Vector", "Vector")}, {})
        elif kind == "water":
            names = {
                "co": ("Vector", None),
                "time": ("Time", 0.0),
                "scale": ("Scale", 4.0),
                "intensity": ("Intensity", 1.0),
                "speed": ("Speed", 0.5),
                "detail": ("Detail", 0.5),
                "bias": ("Bias", 0.6),
            }
            out = {"moved": ("Vector", "Vector"), "mask": ("Mask", "Float")}
            _coded(group, mode, ("common", "extra"), "water", names, out, {"mode": MODES[kind].index(mode)})
        elif kind == "ramp":
            _ramp(group, mode, stops)
        else:
            _curvature(group, mode)
        _trim(group)
        shader_nodes.tidy(group)
    except Exception:
        bpy.data.node_groups.remove(group)
        raise
    return group


_BLEND = "MRelay 叠加 "


def _alone(node):
    """The node, and what feeds only it."""
    out, todo = {node}, [node]
    while todo:
        for socket in todo.pop().inputs:
            for link in socket.links:
                source = link.from_node
                if source not in out and all(x.to_node in out for s in source.outputs for x in s.links):
                    out.add(source)
                    todo.append(source)
    return out


def take_off(tree, core, into):
    """Undoes what lay_on did to one input."""
    old = tree.nodes.get(_BLEND + into)
    if old is None:
        return
    before = old.inputs[6 if old.data_type == "RGBA" else 2]
    source = before.links[0].from_socket if before.is_linked else None
    if source is not None:
        tree.links.new(source, core.inputs[into])
    else:
        core.inputs[into].default_value = before.default_value
    for link in list(before.links):
        tree.links.remove(link)
    for node in _alone(old):
        tree.nodes.remove(node)


def lay_on(tree, core, into, mask, color, value):
    """Mixes a colour or a number into an input of the toon material where the mask says so."""
    take_off(tree, core, into)
    target = core.inputs[into]
    t = toon_nodes._Tree(tree)
    colored = target.type == "RGBA"
    node = t.node("ShaderNodeMix", data_type="RGBA" if colored else "FLOAT", name=_BLEND + into)
    before = node.inputs[6 if colored else 2]
    t.put(before, target.links[0].from_socket if target.is_linked else target.default_value)
    node.inputs[7 if colored else 3].default_value = color if colored else value
    t.put(node.inputs[0], mask)
    t.put(target, node.outputs[2 if colored else 0])


def place(tree, group, coords="uv", scale=1.0):
    """The tool in a material, with where it looks filled in."""
    t = toon_nodes._Tree(tree)
    node = t.node("ShaderNodeGroup", node_tree=group, label=group.name.removeprefix("MRelay "))
    if "Vector" in node.inputs:
        sides = {"uv": "UV", "generated": "Generated"}
        found = t.node("ShaderNodeTexCoord").outputs[sides.get(coords, "Object")]
        if coords == "front":  # drawn on what one sees from the front, not from above
            x, y, z = t.node("ShaderNodeSeparateXYZ", {0: found}).outputs
            found = t.node("ShaderNodeCombineXYZ", {0: x, 1: z, 2: y}).outputs[0]
        t.put(node.inputs["Vector"], t.vec("SCALE", found, scale) if scale != 1.0 else found)
    return node


def mask_of(tree, node, kind, mode="", output=""):
    """0 to 1 from what a tool gives: a distance is 1 inside the shape, with a thin soft edge."""
    out = node.outputs
    if output:
        return out[output]
    if kind == "curvature":
        return out["Convex"]
    if "Mask" in out:
        return out["Mask"]
    t = toon_nodes._Tree(tree)
    if kind == "hexagon" and mode != "dot":  # the gaps between the cells
        return t.step(out["Value"], *((-0.01, 0.01) if mode == "sdf" else (0.8, 0.9)))
    if "Value" in out:
        return out["Value"]
    return t.math("SUBTRACT", 1.0, t.step(out["Distance"], -0.005, 0.005))
