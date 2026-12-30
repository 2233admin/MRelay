# SPDX-License-Identifier: GPL-3.0-only
"""The stack of the scene: a list of operators with their sliders. Moving a slider runs the stack again at once."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import operators, solver, trace

SPECS = {**operators.OPS, "照图": trace.SPEC}
TOOL = {spec["id"]: name for name, spec in SPECS.items()}
SIDES = {"BOTH": "", "LEFT": "左", "RIGHT": "右"}
_quiet = 0


class quiet:
    """Set several sliders without a run for each."""

    def __enter__(self):
        global _quiet
        _quiet += 1

    def __exit__(self, *_):
        global _quiet
        _quiet -= 1


def _changed(self, context):
    if _quiet:
        return
    from . import live

    live.refresh(self.id_data)


def slider(tool, name):
    return f"{tool.lower()}_{name}"


def _sliders():
    out = {}
    for name, spec in SPECS.items():
        for key, p in spec["params"].items():
            common = {"name": p["text"], "min": p["lo"], "max": p["hi"], "update": _changed}
            if (name, key) == ("对称", "to"):
                prop = EnumProperty(
                    name="照到", items=[("-1", "右边", ""), ("1", "左边", "")], update=_changed
                )
            elif p["step"] >= 1:
                prop = IntProperty(default=int(p["start"]), step=int(p["step"]), **common)
            else:
                prop = FloatProperty(default=p["start"], step=p["step"] * 100, precision=2, **common)
            out[slider(spec["id"], key)] = prop
    return out


class MRELAY_PG_groom_step(bpy.types.PropertyGroup):
    __annotations__ = {
        "tool": EnumProperty(name="操作", items=[(i, n, SPECS[n]["text"]) for i, n in TOOL.items()]),
        "enabled": BoolProperty(name="启用", default=True, update=_changed),
        "group": StringProperty(name="组", description="只用在这一组；空着是整头", update=_changed),
        "lock": StringProperty(name="发束", description="只用在这一束；空着是整组", update=_changed),
        "side": EnumProperty(
            name="左右",
            items=[("BOTH", "两边", ""), ("LEFT", "左边", ""), ("RIGHT", "右边", "")],
            update=_changed,
        ),
        "start": FloatProperty(
            name="从哪里开始", description="0 是发根，越大越只动发梢", min=0, max=0.9, step=5, update=_changed
        ),
        "traced": StringProperty(description="照图画的线，按发束"),
        **_sliders(),
    }

    def as_op(self):
        name = TOOL[self.tool]
        op = {n: float(getattr(self, slider(self.tool, n))) for n in SPECS[name]["params"]}
        op["tool"] = name
        for key, value in (("group", self.group), ("lock", self.lock), ("side", SIDES[self.side])):
            if value:
                op[key] = value
        if self.start:
            op["from"] = self.start
        return op


class MRELAY_PG_groom_lock(bpy.types.PropertyGroup):
    """`name` is the lock."""

    group: StringProperty()


class MRELAY_PG_groom_group(bpy.types.PropertyGroup):
    """`name` is the group."""

    layer: IntProperty(name="层次", description="小的在里面，大的盖在外面", default=2, min=0, max=9)


class MRELAY_PG_groom_problem(bpy.types.PropertyGroup):
    kind: StringProperty()
    lock: StringProperty()
    text: StringProperty()
    at: FloatVectorProperty(size=3)


def _skin(self, obj):
    return obj.type == "MESH" and "mrelay_hair" not in obj


class MRELAY_PG_groom(bpy.types.PropertyGroup):
    steps: CollectionProperty(type=MRELAY_PG_groom_step)
    index: IntProperty()
    locks: CollectionProperty(type=MRELAY_PG_groom_lock)
    groups: CollectionProperty(type=MRELAY_PG_groom_group)
    problems: CollectionProperty(type=MRELAY_PG_groom_problem)
    problem: IntProperty()
    group: IntProperty()
    head: PointerProperty(
        name="头", type=bpy.types.Object, poll=_skin, description="头发要避开它，尺寸也按它的高度算"
    )
    body: PointerProperty(name="身体", type=bpy.types.Object, poll=_skin, description="头发要避开它")
    gap: FloatProperty(
        name="发束间距", default=solver.Settings.gap, min=0.002, max=0.05, step=0.1, precision=3
    )
    skin: FloatProperty(name="离皮肤", default=solver.Settings.skin, min=0.0, max=0.1, step=0.1, precision=3)
    live: BoolProperty(name="拖动时实时变形", default=True)
    state: EnumProperty(items=[("NONE", "", ""), ("SHAPED", "", ""), ("SOLVED", "", "")])
    note: StringProperty()
    over: StringProperty(description="谁压在谁上面，JSON")
    say: StringProperty(name="说一句", description="对点中的那束要怎么改，如“发尖再细点”")
    words: StringProperty(description="对某一束说的话，JSON")
    held: StringProperty(description="留出来只在最后验收的视图，JSON")
    log: StringProperty(description="最近做过什么，JSON")


classes = (
    MRELAY_PG_groom_step,
    MRELAY_PG_groom_lock,
    MRELAY_PG_groom_group,
    MRELAY_PG_groom_problem,
    MRELAY_PG_groom,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_groom = PointerProperty(type=MRELAY_PG_groom)
    from . import sliders  # it needs the operations, and these need this module

    sliders.register()


def unregister():
    from . import sliders

    sliders.unregister()
    del bpy.types.Scene.mrelay_groom
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
