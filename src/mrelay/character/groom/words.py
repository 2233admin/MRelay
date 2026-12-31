# SPDX-License-Identifier: GPL-3.0-only
"""What a person said about a lock, and what was done last, kept in the file: whoever opens it next can go on from there."""

from __future__ import annotations

import json

from ...core.ops import REGISTRY
from . import store

KEEP = 8  # so many of the last changes are remembered
# they have an undo step and leave the hair alone all the same
QUIET = {"groom.check", "groom.gauge", "groom.show", "groom.views", "groom.versus", "groom.read"}


def load(state):
    return json.loads(state.words) if state.words else []


def add(state, lock, text):
    state.words = json.dumps([*load(state), {"lock": lock, "text": text[:200]}], ensure_ascii=False)


def done(state, index):
    rows = load(state)
    if index >= len(rows):
        raise ValueError(f"一共 {len(rows)} 句，没有第 {index} 句")
    row = rows.pop(index)
    state.words = json.dumps(rows, ensure_ascii=False)
    return f"{row['lock'] or '整头'}：{row['text']}"


def picked(context):
    """The lock under the active face of the hair one is working on, or nothing."""
    obj = context.active_object
    if not store.is_hair(obj) or not obj.select_get():
        return ""
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    face = obj.data.polygons.active
    if not 0 <= face < len(obj.data.polygons):
        return ""
    return json.loads(obj[store.KEY])["name"][obj.data.attributes["hair_lock"].data[face].value]


def log(state):
    return json.loads(state.log) if state.log else []


def _after(op, actor, values, result):
    """Every change of the hair leaves one line. What needs no undo has changed nothing in the scene."""
    if not op.id.startswith("groom.") or not op.undo or op.id in QUIET or not result.ok:
        return
    import bpy

    state = getattr(bpy.context.scene, "mrelay_groom", None)
    if state is None:
        return
    row = {"op": op.id, "said": result.message.splitlines()[0][:80] if result.message else ""}
    state.log = json.dumps([*log(state), row][-KEEP:], ensure_ascii=False)


def brief(state):
    """What the next one has to know, in a few lines."""
    many = {}
    for p in state.problems:
        many[p.kind] = many.get(p.kind, 0) + 1
    return {
        "words": load(state),
        "last": log(state)[-3:],
        "problems": many,
        "over": json.loads(state.over) if state.over else [],
        "held": json.loads(state.held) if state.held else [],
    }


REGISTRY.add_observer(_after)
