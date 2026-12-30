# SPDX-License-Identifier: GPL-3.0-only
"""The numbers of a hair style as sliders in the panel.

They keep nothing themselves: reading looks the number up in the style, moving one changes the style and builds that group
again. So the panel and an agent that calls `groom.set_params` always see the same hair."""

from __future__ import annotations

import json
from functools import lru_cache

import bpy
from bpy.props import FloatProperty, IntProperty, StringProperty

from . import author, style

WHOLE = {"count", "smoothness", "tips", "seed", "uneven_width", "uneven_curve"}
# what is changed most, in the order one works in; the rest is folded away
FIRST = {
    "guide": ("height", "offset", "fit_x", "fit_y", "flare"),
    "fill": ("count", "position", "interval", "bend", "uneven", "uneven_length", "uneven_cut"),
    "hair": (
        "length",
        "width",
        "thickness",
        "join",
        "groove",
        "tips",
        "fork",
        "taper",
        "sweep",
        "hook",
        "hook_side",
    ),
    "base": tuple(style.BASE),
}
NAMES = {"guide": "引导面", "fill": "排列", "hair": "发束", "base": "底发"}


@lru_cache(maxsize=2)
def _read(text):
    return json.loads(text)


def groups_of(scene):
    """The groups made here, to look at only."""
    text = scene.get(author.KEY)
    return _read(text)["groups"] if text else []


def group_of(scene):
    """The one of them that is picked in the panel; None for hair that was not made here."""
    state = scene.mrelay_groom
    if not 0 <= state.group < len(state.groups):
        return None
    name = state.groups[state.group].name
    return next((g for g in groups_of(scene) if g["name"] == name), None)


def _path(scene, group, table, key):
    if table != "hair":
        return f"{table}.{key}"
    lock = scene.mrelay_hair.lock
    if not lock:
        return f"hair.{key}"
    try:
        (which,) = author._locks(group, lock)
    except ValueError:  # the name of a lock in another group
        return f"hair.{key}"
    return f"each.{which}.{key}" if group["kind"] == "fill" else f"{which}.{key}"


def _value(scene, table, key):
    group = group_of(scene)
    start = (style.TABLES[table] | (style.EACH if table == "hair" else {}))[key]["start"]
    if group is None:
        return start
    path = _path(scene, group, table, key)
    own = group.get(table, {})
    if path.startswith("each."):
        own = {**own, **group["each"].get(path.split(".")[1], {})}
    elif not path.startswith(f"{table}."):
        own = {**own, **style.strand_of(group, path.partition(".")[0])["hair"]}
    return own.get(key, start)


def _change(scene, table, key, value):
    group = group_of(scene)
    if group is None:
        return
    data = author.read(scene)
    mine = style.group_of(data, group["name"])
    style.change(mine, _path(scene, mine, table, key), value)
    author._make(bpy.context, data, [mine["name"]])


def _slider(table, key, p):
    whole = key in WHOLE

    def get(self):
        value = _value(self.id_data, table, key)
        return round(value) if whole else float(value)

    def put(self, value):
        _change(self.id_data, table, key, value)

    kind = IntProperty if whole else FloatProperty
    text, _, more = p["text"].partition("，")
    return kind(name=text, description=more or p["text"], min=p["lo"], max=p["hi"], get=get, set=put)


def _all():
    for table, known in style.TABLES.items():
        for key, p in (known | (style.EACH if table == "hair" else {})).items():
            if "lo" in p:
                yield table, key, p


class MRELAY_PG_hair(bpy.types.PropertyGroup):
    __annotations__ = {f"{table}_{key}": _slider(table, key, p) for table, key, p in _all()} | {
        "lock": StringProperty(name="只改这一束", description="空着就改整组")
    }


def shown(scene, group):
    """[(table, its sliders to show first, the others)] for a group; `length` only means something for one lock."""
    one = "." in (path := _path(scene, group, "hair", "tips")) and not path.startswith("hair.")
    out = []
    for table in ("base",) if group["kind"] == "base" else ("guide", "fill", "hair"):
        if table == "fill" and group["kind"] != "fill":
            continue
        keys = [
            k
            for t, k, _ in _all()
            if t == table and (k != "length" or t != "hair" or (one and group["kind"] == "fill"))
        ]
        first = [k for k in FIRST[table] if k in keys]
        out.append((table, first, [k for k in keys if k not in first]))
    return out


def register():
    bpy.utils.register_class(MRELAY_PG_hair)
    bpy.types.Scene.mrelay_hair = bpy.props.PointerProperty(type=MRELAY_PG_hair)


def unregister():
    del bpy.types.Scene.mrelay_hair
    bpy.utils.unregister_class(MRELAY_PG_hair)
