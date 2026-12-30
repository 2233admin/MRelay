# SPDX-License-Identifier: GPL-3.0-only
"""What a joint does to a stocking: drawn thin over the outside of the bend, in folds on the inside.

Every edge of the cloth is compared with how long it was when the stocking was put on, along the leg only.
Cloth slides over skin, so the strain is not left where the skin has it but spreads round the joint. Where it
is negative there is cloth too much, and that has to stand up: a wave of length L that takes up the share e of
the cloth is L / pi * sqrt(e) high. No hand and no key is needed: it follows from the pose.
"""

import heapq
import math

import numpy as np

from . import wet

JOINT = "mrelay_joint"  # how far drawn out along the leg (less than 0: pushed together), mm from the top, 1
FIX = "mrelay_joint_fix"  # what the measured width has to be taken times, for the strain has spread
REST, AXIS = "joint_rest", "joint_axis"
LONG = 13.0  # mm from fold to fold
SPREAD = 45


def mark(mesh, points, mm):
    """Keeps how the cloth lies now, how far along the leg each point is, and which way that runs there."""
    count, points = len(points), np.asarray(points, dtype=float)
    ends = np.empty(2 * len(mesh.edges), dtype=np.int64)
    mesh.edges.foreach_get("vertices", ends)
    a, b = ends.reshape(-1, 2).T
    size = np.linalg.norm(points[a] - points[b], axis=1)
    near = [[] for _ in range(count)]
    for i, j, far in zip(a.tolist(), b.tolist(), size.tolist(), strict=True):
        near[i].append((j, far))
        near[j].append((i, far))
    cell, run, tall = np.median(size), np.full(count, np.inf), points[:, 2]
    for first in np.argsort(-tall).tolist():
        if np.isfinite(run[first]):
            continue
        # A leg of its own: from its top edge down, over the cloth and not through the air.
        seen, stack = {first}, [first]
        while stack:
            for j, _ in near[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        line = [(0.0, k) for k in seen if tall[k] > tall[first] - 1.5 * cell]
        for _, k in line:
            run[k] = 0.0
        heapq.heapify(line)
        while line:
            far, i = heapq.heappop(line)
            if far > run[i]:
                continue
            for j, step in near[i]:
                if far + step < run[j]:
                    run[j] = far + step
                    heapq.heappush(line, (far + step, j))
    way = points[b] - points[a]
    way *= ((run[b] - run[a]) / np.maximum(size, 1e-12) ** 2)[:, None]
    many = np.maximum(np.bincount(a, minlength=count) + np.bincount(b, minlength=count), 1)

    def mean(of_a, of_b):
        return (
            np.stack(
                [
                    np.bincount(a, of_a[:, k], count) + np.bincount(b, of_b[:, k], count)
                    for k in range(of_a.shape[1])
                ],
                axis=1,
            )
            / many[:, None]
        )

    axis = mean(way, way)
    for _ in range(12):
        axis = (axis + mean(axis[b], axis[a])) / 2
    axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
    # Steps from point to point run in zigzags: smooth, or the folds would be ragged.
    run = run[:, None]
    for _ in range(12):
        run = (run + mean(run[b], run[a])) / 2
    for name, value in ((REST, points), (AXIS, axis)):
        mesh.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", value.ravel())
    mesh.attributes.new("joint_run", "FLOAT", "POINT").data.foreach_set("value", run[:, 0] / mm)


def _named(t, name, kind="FLOAT"):
    return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]


def _keep(t, body, name, value, kind="FLOAT", domain="POINT"):
    node = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": body, "Name": name}, data_type=kind, domain=domain
    )
    t.put(next(k for k in node.inputs if k.name == "Value" and k.enabled), value)
    return node.outputs[0]


def _blur(t, value, rounds, kind="FLOAT", weight=None):
    node = t.node("GeometryNodeBlurAttribute", data_type=kind)
    t.put(next(k for k in node.inputs if k.enabled), value)
    node.inputs["Iterations"].default_value = rounds
    if weight is not None:
        t.put(node.inputs["Weight"], weight)
    return next(k for k in node.outputs if k.enabled)


def strain(t, body, thin, crease):
    """Measures the cloth against how it was put on, and lets it bridge the crease behind a joint."""
    m, vec = t.math, t.vec
    ends = t.node("GeometryNodeInputMeshEdgeVertices").outputs
    rest, axis = _named(t, REST, "FLOAT_VECTOR"), _named(t, AXIS, "FLOAT_VECTOR")

    def there(field, end):
        node = t.node("GeometryNodeFieldAtIndex", data_type="FLOAT_VECTOR", domain="POINT")
        t.put(next(k for k in node.inputs if k.name == "Value" and k.enabled), field)
        t.put(node.inputs["Index"], ends[end])
        return next(k for k in node.outputs if k.enabled)

    was = vec("SUBTRACT", there(rest, 1), there(rest, 0))
    long = m("MAXIMUM", vec("LENGTH", was), 1e-12)
    ratio = m("DIVIDE", vec("LENGTH", vec("SUBTRACT", ends[3], ends[2])), long)
    along = m("DIVIDE", vec("DOT_PRODUCT", was, there(axis, 0)), long)
    along = m("ADD", m("POWER", m("ABSOLUTE", along), 4.0), 1e-4)
    body = _keep(t, body, "joint_w", along, domain="EDGE")
    body = _keep(t, body, "joint_r", m("MULTIPLY", along, ratio), domain="EDGE")
    raw = m("DIVIDE", _named(t, "joint_r"), m("MAXIMUM", _named(t, "joint_w"), 1e-9))
    body = _keep(t, body, "joint_raw", _blur(t, raw, 4))
    body = _keep(t, body, "joint_s", _blur(t, m("SUBTRACT", raw, 1.0), SPREAD))
    # Cloth that is too much creeps farther along the leg than cloth that is drawn out.
    body = _keep(t, body, "joint_p", _blur(t, m("MINIMUM", m("SUBTRACT", raw, 1.0), 0.0), 3 * SPREAD))
    s = _named(t, "joint_s")
    out, pushed = m("MAXIMUM", s, 0.0), m("MULTIPLY", _named(t, "joint_p"), 1.6)
    pushed = m("MULTIPLY", pushed, m("SUBTRACT", 1.0, t.step(s, 0.0, 0.08)))
    fix = m("DIVIDE", m("ADD", 1.0, m("MULTIPLY", s, thin)), m("MAXIMUM", _named(t, "joint_raw"), 0.05))
    body = _keep(t, body, FIX, m("SQRT", m("MAXIMUM", fix, 0.05)))
    parts = {
        0: m("ADD", m("MULTIPLY", out, thin), m("MULTIPLY", pushed, crease)),
        1: _named(t, "joint_run"),
        2: 1.0,
    }
    body = _keep(t, body, JOINT, t.node("ShaderNodeCombineXYZ", parts).outputs[0], "FLOAT_VECTOR")
    # Where the flesh folds in on itself the cloth goes straight across.
    folded = t.step(m("SUBTRACT", 1.0, _named(t, "joint_raw")), 0.08, 0.35)
    body = _keep(t, body, "joint_f", folded)
    for rounds in (30, 10):
        here = t.node("GeometryNodeInputPosition").outputs[0]
        normal = t.node("GeometryNodeInputNormal").outputs[0]
        off = vec("SUBTRACT", _blur(t, here, rounds, "FLOAT_VECTOR", _named(t, "joint_f")), here)
        # Only ever outwards: beside the crease the middle of its neighbours lies inside the leg.
        off = vec("SCALE", normal, m("MAXIMUM", vec("DOT_PRODUCT", off, normal), 0.0))
        body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": off}).outputs[0]
    return body


def fold(t, joint, place, mm):
    """(height of the folds there in the units of the scene): the same in the shape and in the material."""
    m, vec = t.math, t.vec
    s, run, _ = t.node("ShaderNodeSeparateXYZ", {0: joint}).outputs
    # Cloth takes a little pushing before it buckles, and the measure is out by some hundredths;
    # and folds that touch cannot rise any more.
    much = m("MINIMUM", m("MAXIMUM", m("SUBTRACT", m("MULTIPLY", s, -1.0), 0.035), 0.0), 0.45)
    high = m("MULTIPLY", m("SQRT", much), LONG / math.pi)
    at = vec("SCALE", place, m("DIVIDE", 1.0, m("MAXIMUM", mm, 1e-9)))

    def cloud(scale, detail):
        return t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": scale, "Detail": detail}).outputs[
            "Factor"
        ]

    # They do not run round like rings: they wander, split, and one ends where the next begins.
    wander = m("MULTIPLY", m("SUBTRACT", cloud(0.022, 1.0), 0.5), 5.0)
    turn = m("MULTIPLY", m("ADD", m("DIVIDE", run, LONG), wander), math.tau)
    ridge = m("POWER", m("MULTIPLY_ADD", m("SINE", turn), 0.5, 0.5), 2.2)
    ends = m("MULTIPLY_ADD", t.step(cloud(0.04, 0.0), 0.36, 0.6), 0.8, 0.2)
    return m("MULTIPLY", m("MULTIPLY", m("MULTIPLY", ridge, ends), high), mm)


def rise(t, body, mm):
    """Lifts the folds off the leg."""
    normal = t.node("GeometryNodeInputNormal").outputs[0]
    high = fold(t, _named(t, JOINT, "FLOAT_VECTOR"), _named(t, wet.PLACE, "FLOAT_VECTOR"), mm)
    given = {"Geometry": body, "Offset": t.vec("SCALE", normal, high)}
    body = t.node("GeometryNodeSetPosition", given).outputs[0]
    for name in (REST, AXIS, "joint_run", "joint_w", "joint_r", "joint_raw", "joint_s", "joint_p", "joint_f"):
        body = t.node("GeometryNodeRemoveAttribute", {"Geometry": body, "Name": name}).outputs[0]
    return body


def shaded(t, mm):
    """(height of the folds for the bump, 1 where the cloth knows its joints)"""
    node = t.node("ShaderNodeAttribute", attribute_name=JOINT).outputs["Vector"]
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    return fold(t, node, place, mm), t.node("ShaderNodeSeparateXYZ", {0: node}).outputs[2]
