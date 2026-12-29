"""Generates a bpy Operator for every registered operation."""

from __future__ import annotations

import bpy

from ..core.ops import REGISTRY, Operation, Param
from . import prefs

_classes: list[type] = []
after_run: list = []


def idname(op: Operation) -> str:
    return "mrelay." + op.id.replace(".", "_")


def _prop(p: Param):
    kw = {"name": p.label}
    if p.kind in ("int", "float"):
        kw["default"] = p.default if p.default is not None else 0
        if p.subtype:
            kw["subtype"] = p.subtype
        if p.min is not None:
            kw["min"] = p.min
        if p.max is not None:
            kw["max"] = p.max
        if p.subtype and p.kind == "float":
            kw["subtype"] = p.subtype
        return (bpy.props.IntProperty if p.kind == "int" else bpy.props.FloatProperty)(**kw)
    if p.kind == "bool":
        return bpy.props.BoolProperty(default=bool(p.default), **kw)
    if p.kind == "enum":
        return bpy.props.EnumProperty(
            items=[(c, c, "") for c in p.choices], default=p.default or p.choices[0], **kw
        )
    if p.subtype:
        kw["subtype"] = p.subtype
    elif p.kind == "path":
        kw["subtype"] = "FILE_PATH"
    return bpy.props.StringProperty(default=p.default or "", **kw)


def needs_dialog(op: Operation, given=()) -> bool:
    """Undoable ops run at once and are tweaked in Adjust Last Operation; others ask first."""
    return any(p.name not in given and (p.required or op.ask or not op.undo) for p in op.params)


def redraw_sidebars(context):
    for window in getattr(context.window_manager, "windows", ()):
        for area in window.screen.areas if window.screen else ():
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "UI":
                        region.tag_redraw()


def _make(op: Operation) -> type:
    def invoke(self, context, event):
        given = {p.name for p in op.params if self.properties.is_property_set(p.name)}
        if needs_dialog(op, given):
            return context.window_manager.invoke_props_dialog(self, title=op.label)
        return self.execute(context)

    def execute(self, context):
        values = {p.name: getattr(self, p.name) for p in op.params}
        result = REGISTRY.invoke(
            op.id, values, context, actor="human", log_path=prefs.log_dir() / "runs.jsonl"
        )
        if result.message:
            self.report({"INFO"} if result.ok else {"ERROR"}, result.message)
        for hook in after_run:
            hook(context)
        redraw_sidebars(context)
        return {"FINISHED"} if result.ok else {"CANCELLED"}

    return type(
        "MRELAY_OT_" + op.id.replace(".", "_"),
        (bpy.types.Operator,),
        {
            "bl_idname": idname(op),
            "bl_label": op.label,
            "bl_description": op.description,
            "bl_options": {"REGISTER", "UNDO"} if op.undo else {"REGISTER"},
            "__annotations__": {p.name: _prop(p) for p in op.params},
            "execute": execute,
            "invoke": invoke,
        },
    )


def register():
    for op in REGISTRY.all():
        cls = _make(op)
        bpy.utils.register_class(cls)
        _classes.append(cls)


def unregister():
    while _classes:
        bpy.utils.unregister_class(_classes.pop())
