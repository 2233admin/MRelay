# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Listens where operations are run and writes down what each did to the figure in the scene. What changed between two
operations was done without the tool; that is told at the next moment."""

from __future__ import annotations

import contextlib
import hashlib
import json
import time

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY
from . import loop, moments, record, story, walk
from .ops import _folder

QUIET = {"asset.watch", "asset.unwatch", "asset.play", "asset.film"}  # only show what there is
KEEPERS = {
    "asset.walk",
    "asset.keep",
    "asset.back",
    "asset.only",
    "asset.line",
    "asset.change",
    "asset.again",
}
# these look, or write what led to a moment themselves
_open: list = []  # the operations that are running, the outer one first
_left: dict = {}  # folder -> the parts as the last operation left them
_strange: dict = {}  # folder -> parts that changed between operations, until the next moment
_broken: dict = {}  # folder -> parts that an operation changed before it failed, until the next moment
_made: dict = {}  # folder -> names of objects that operations made, which may become parts later


def _plain(thing):
    """The settings of a piece of Blender data that are numbers, words or switches."""
    for prop in thing.bl_rna.properties:
        if prop.is_readonly or prop.type in {"POINTER", "COLLECTION"}:
            continue
        value = getattr(thing, prop.identifier)
        yield prop.identifier, tuple(value) if getattr(prop, "is_array", False) else value


def _points(items, name, wide, kind=np.float32):
    out = np.empty(len(items) * wide, kind)
    items.foreach_get(name, out)
    return out.tobytes()


def _print(obj):
    """The state of one object from its own data alone: nothing is evaluated, so it can be taken at every step."""
    sign = hashlib.sha256(repr((obj.name, obj.get(walk.PART), walk.COVER in obj, obj.hide_render)).encode())
    sign.update(repr((obj.parent and obj.parent.name, [tuple(q) for q in obj.matrix_basis])).encode())
    sign.update(repr([(m.type, *_plain(m)) for m in obj.modifiers]).encode())
    for m in obj.modifiers:
        if m.type == "NODES":
            sign.update(repr([(k, str(q)) for k, q in m.items()]).encode())
    sign.update(
        repr([(s.material.name, *walk._plain(s.material)) for s in obj.material_slots if s.material]).encode()
    )
    data = obj.data
    if obj.type == "MESH":
        sign.update(_points(data.vertices, "co", 3) + _points(data.loops, "vertex_index", 1, np.int32))
        sign.update(_points(data.polygons, "material_index", 1, np.int32))
        for layer in data.color_attributes:
            sign.update(_points(layer.data, "color", 4))
        for key in data.shape_keys.key_blocks if data.shape_keys else ():
            sign.update(repr(key.value).encode() + _points(key.data, "co", 3))
    elif obj.type == "CURVE":
        sign.update(repr([*_plain(data)]).encode())
        for line in data.splines:
            points, wide = (line.bezier_points, 3) if line.type == "BEZIER" else (line.points, 4)
            sign.update(
                _points(points, "co", wide) + _points(points, "radius", 1) + _points(points, "tilt", 1)
            )
            if line.type == "BEZIER":
                sign.update(_points(points, "handle_left", 3) + _points(points, "handle_right", 3))
    return sign.digest()


def prints():
    """{part: its state}, along with the objects that it hangs on or is shaped by."""
    have, seen = walk._tagged()[0], {}
    out = {}
    for part, objects in have.items():
        for obj in (needs := walk._with_needs(objects)):
            if obj not in seen:
                seen[obj] = _print(obj)
        out[part] = b"".join(sorted(seen[o] for o in needs))
    return out


def _here(home):
    """The same for a figure; None if the scene holds another one."""
    return prints() if bpy.context.scene.get(walk.ASSET) in (None, home.name) else None


def _differ(a, b):
    return sorted(p for p in {**a, **b} if a.get(p) != b.get(p))


def _home(op, values):
    """The folder of the figure an operation works on; None if there is none or it keeps no history."""
    name = values.get("name") if op.id.startswith("asset.") else None
    name = name or bpy.context.scene.get(walk.ASSET)
    try:
        home = _folder(name) if isinstance(name, str) else None
    except ValueError:
        return None
    return home if home and (home / "walk.json").is_file() else None


def _loose(home):
    """What operations made that is no part yet."""
    have = bpy.context.scene.objects
    return {n: _print(have[n]) for n in _made.get(home, ()) if n in have and walk.PART not in have[n]}


def _on():
    """What an operation works on when no name is given."""
    here = bpy.context.view_layer.objects
    return {"active": here.active.name if here.active else "", "selected": [o.name for o in here.selected]}


def _before(op, actor, values):
    home = None if op.id in QUIET else _home(op, values)
    if op.id == "asset.cover" and home is None:  # the one that begins a figure
        with contextlib.suppress(ValueError):
            home = _folder(values["name"])
    now = _here(home) if home else None
    if home in _left and now is not None:
        _strange.setdefault(home, set()).update(_differ(_left[home], now))
    _open.append(
        {"values": values, "home": home, "was": now, "from": time.perf_counter(),
         "count": len(moments.read(home)) if home else 0}
        | ({"again": story.portable(values, prefs.project_root()), "on": _on(), "loose": _loose(home),
            "names": {o.name for o in bpy.context.scene.objects}} if home and not _open else {})
    )  # fmt: skip


def _again(op, result, ran, changed, home):
    """What is needed to run this operation once more; None if it did nothing to the figure or what may become it."""
    have = {o.name for o in bpy.context.scene.objects}
    new = sorted(have - ran["names"])
    _made.setdefault(home, set()).update(new)
    if op.id in KEEPERS or not (changed or new or ran["loose"] != {
        n: q for n, q in _loose(home).items() if n not in new
    }):  # fmt: skip
        return None
    if (
        not result.ok
    ):  # it broke off in the middle: what it did is there, but cannot be had again by running it
        _broken.setdefault(home, set()).update(changed)
        return None
    params, lost, files = ran["again"]
    out = {"do": "op", "op": op.id, "params": params}
    if op.id == story.SCRIPT:
        told = result.outputs
        params, lost, files = story.portable(told["numbers"], prefs.project_root())
        out = {k: told[k] for k in ("file", "function", "text")} | {"do": "script", "params": params}
    more = {"on": ran["on"], "changed": changed, "new": new, "lost": lost, "files": files}
    return out | {k: q for k, q in more.items() if q}


def did(home, number, before, now):
    """The steps that led from the moment before to this one: operations as they were run, then what a look took for
    a part, then what was done by hand. Called while the moment is being kept."""
    differ = set(_differ(before, now))
    steps = [q["again"] for q in record.read(home) if q["to"] == number and "again" in q and not q["deep"]]
    touched = {p for q in steps for p in q.get("changed", ())}
    if _open and _open[0]["values"] and _open[0]["home"] == home and "made" in _open[0]["values"]:
        made = json.loads(_open[0]["values"]["made"] or "{}")
        made = {p: [q] if isinstance(q, str) else list(q) for p, q in made.items()}
        ours = _made.get(home, set())
        if tags := {p: q for p, q in made.items() if p in differ and ours.issuperset(q)}:
            steps.append({"do": "tag", "made": tags, "parts": sorted(tags)})
            touched |= tags.keys()
    mixed = (_strange.get(home, set()) | _broken.pop(home, set())) & touched
    if hand := (differ - touched) | mixed:
        steps.append(story.by_hand(hand, mixed))
    return steps


def _steer(op, actor, result, home):
    """What the person says goes into the next answer that an agent gets about the figure."""
    if actor == "human":
        if op.id == "asset.said" and result.ok:
            loop.say(home, result.outputs["words"][: loop.LONGEST])
        return
    words, new = loop.remind(home)
    result.message += words
    if new:
        result.outputs["person"] = new


def _after(op, actor, values, result):
    ran = _open.pop() if _open and _open[-1]["values"] is values else None  # None: it was refused
    home = None if op.id in QUIET else _home(op, values)
    if home is None:
        return
    count, now = len(moments.read(home)), _here(home)
    changed = _differ(ran["was"] or {}, now) if ran and now is not None else []
    again = _again(op, result, ran, changed, home) if ran and "again" in ran else None
    kept = ran and count > ran["count"] and op.id != "asset.cover"  # that one keeps what was there before
    row = {
        "op": op.id,
        "label": op.label,
        "actor": actor,
        "params": values,
        "ok": result.ok,
        "said": result.message,
        "ms": round((time.perf_counter() - ran["from"]) * 1000) if ran else 0,
        "to": count if kept else count + 1,
        "changed": changed,
        "deep": len(_open),
    }
    record.add(home, row, again)
    if not _open:
        _steer(op, actor, result, home)
    if now is not None:
        _left[home] = now


def strange(home, before, now, number):
    """The parts that came to be as they are now without an operation, since the moment `before`; `number`: of the
    moment that is being kept."""
    log, apart = record.read(home), _strange.pop(home, set())
    if not log or not before:  # nobody was listening yet
        return sorted(apart)
    explained = record.since(log, number)
    if _open and _open[0]["was"] is not None:
        explained |= set(_differ(_open[0]["was"], prints()))
    return sorted(apart | set(record.outside(before["parts"], now, explained)))


@bpy.app.handlers.persistent
def _forget(*_):
    _left.clear()
    _strange.clear()
    _broken.clear()
    _made.clear()


def register():
    REGISTRY.add_before(_before)
    REGISTRY.add_observer(_after)
    bpy.app.handlers.load_pre.append(_forget)


def unregister():
    REGISTRY.remove_before(_before)
    REGISTRY.remove_observer(_after)
    if _forget in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_forget)
    _open.clear()
    _forget()
