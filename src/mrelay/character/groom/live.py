# SPDX-License-Identifier: GPL-3.0-only
"""Run the stack of a scene: from the points before the stack, through every operator, on request through the solver."""

from __future__ import annotations

import bpy
import numpy as np

from . import check, guide, operators, over, props, solver, store, trace, views

VIEWS = "mrelay_hair_views"  # how the drawing lies over the model, kept on the scene

RULER = "mrelay_ruler"  # on hair that is only there to measure by


def hair(scene):
    return sorted((o for o in scene.objects if store.is_hair(o) and RULER not in o), key=lambda o: o.name)


def _skin(state):
    return [o for o in (state.head, state.body) if o is not None]


def frame(scene, objects):
    state = scene.mrelay_groom
    if state.head is not None:
        points, _ = store.skin(state.head)
    else:  # no head given: the upper part of the hair is about as high as the head it sits on
        points = np.concatenate([store.world(o)[0] for o in objects])
        wide = np.ptp(points[points[:, 2] >= np.quantile(points[:, 2], 0.6)], axis=0)[0]
        top = points[:, 2].max()
        points = points[points[:, 2] >= top - 1.15 * wide]
    if np.ptp(points[:, 2]) < 1e-9:
        raise ValueError("量不出头的大小，请指定头的网格")
    return store.Frame(points.min(0), points.max(0))


def leave_edit(scene):
    """Edit mode keeps its own copy of the points: go out of it, so that what was dragged there counts."""
    active = bpy.context.view_layer.objects.active
    if active is not None and active.mode != "OBJECT" and store.is_hair(active):
        bpy.ops.object.mode_set(mode="OBJECT")


def busy(scene):
    return any(o.mode != "OBJECT" for o in hair(scene))


def place(scene):
    """The head as a guide needs it, and how to get from its units to the scene."""
    state = scene.mrelay_groom
    if state.head is None:
        raise ValueError("先在头发面板里指定头的网格")
    where = frame(scene, [])

    def units(obj):
        points, faces = store.skin(obj)
        return (points - where.middle) * where.scale + store.MIDDLE, faces

    body = state.body if state.body is not state.head else None
    made = store.once("head", lambda: guide.Head(*units(state.head), units(body) if body else None))
    return made, where


def _traced(scene, step, meshes, points):
    seen, _ = views.load(scene.get(VIEWS, ""))
    table = trace.load(step.traced)
    if not table:
        return points, "照图：还没有画线"
    if not seen:
        raise ValueError("还没有标定设定图，先用 groom.views")
    net = guide.Guide(place(scene)[0], {"height": 2.0, "offset": 0, "fit_x": 1, "fit_y": 1})
    points, _, said = trace.run(meshes, table, points, seen, net, step.trace_amount)
    return points, "；".join(said)


def around(scene, where):
    """What the hair has to respect: the skin in head units, the layers of the groups, and who lies over whom."""
    state, bodies = scene.mrelay_groom, []
    for o in _skin(state):
        p, faces = store.skin(o)
        bodies.append(((p - where.middle) * where.scale + store.MIDDLE, faces))
    return bodies, {**solver.LAYER, **{g.name: g.layer for g in state.groups}}, over.everything(state)


def listed(scene, found, where):
    """Problems into the list of the panel, which is saved with the file."""
    state = scene.mrelay_groom
    state.problems.clear()
    for item in found:
        row = state.problems.add()
        row.kind, row.lock, row.text = item["kind"], item["lock"], item["text"]
        row.at = where.place(item["at"]).tolist()


def runnable(scene):
    """The hair, once it is known that the stack can run on it. Whoever changes something and runs the stack then asks
    first, or a refusal would leave the change behind. No hair is no hindrance: a stack may be built before it."""
    objects = hair(scene)
    if len({o.data for o in objects}) < len(objects):
        raise ValueError("有两个头发物体共用一份网格，先设为单一用户")
    return objects


def _run(scene, solve, keep=None):
    state = scene.mrelay_groom
    objects = runnable(scene)
    if not objects:
        raise ValueError("场景里还没有识别过的发束")
    where = frame(scene, objects)
    meshes, rest = {}, {}
    for o in objects:
        x = store.read(o)
        rest[o.name] = store.rest_points(o, x[0])
        meshes[o.name] = (where.into(o, rest[o.name]), *x[1:])
    points = {k: x[0] for k, x in meshes.items()}
    notes = []
    for step in state.steps:
        if step.enabled:
            op = step.as_op()
            if why := operators.wrong(op, props.SPECS[op["tool"]]["params"]):
                raise ValueError(why)
            if step.tool == "TRACE":
                points, said = _traced(scene, step, meshes, points)
                notes += [said] if said else []
                continue
            points, said = operators.run(meshes, op, points)
            if not said["locks"]:
                notes.append(f"{op['tool']}：没有选中任何发束")
            elif said["note"]:
                notes.append(said["note"])
    report = {}
    if solve:
        bodies, layers, told = around(scene, where)
        settings = solver.Settings(
            gap=state.gap, skin=state.skin, layers=tuple(layers.items()), over=tuple(told)
        )
        shaped = {k: (points[k], *x[1:]) for k, x in meshes.items()}
        points, report = solver.solve(shaped, bodies, settings)
    for o in objects:
        store.write(o, where.out(o, points[o.name]), rest[o.name])
        if (
            solve and keep and keep(o)
        ):  # as if a hand had moved it there, or the next run would bring it all back
            store.moved_from(o, where.out(o, shaped[o.name][0]))
    state.note = "；".join(notes)
    state.problems.clear()
    state.state = "SOLVED" if solve else "SHAPED"
    if solve:
        listed(scene, check.inspect(meshes, bodies, points, layers, told), where)
    return report


def run(scene, solve=False, keep=None):
    leave_edit(scene)
    return _run(scene, solve, keep)


def refresh(scene):
    """After a slider moved. Never raises: a slider has nobody to report to but the panel."""
    state = scene.mrelay_groom
    if not state.live or busy(scene):
        return
    try:
        _run(scene, False)
    except ValueError as error:
        state.note = str(error)
