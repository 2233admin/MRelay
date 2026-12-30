from __future__ import annotations

import bpy

from ..character.groom import block, live, look, operators, props, sliders, trace, words
from .catalog import ENTRIES
from .common import available, idname, op, pending, result_line
from .production import Child

PRESETS = ("短发", "长直", "双马尾")
# buttons of this panel only, drawn with `act`: the catalogue has no entry for them
OWN = frozenset(
    f"groom.{n}"
    for n in [
        "add_group",
        "check",
        "convert",
        "delete",
        "cap",
        "draw",
        "duplicate",
        "finish",
        "fit",
        "flip",
        "guide",
        "load_preset",
        "look",
        "merge",
        "repair",
        "save_preset",
        "tell",
        "trace",
        "versus",
        "views",
    ]
)


def act(layout, ident, text, icon="NONE", /, **values):
    """A button for an operation that has no place of its own in the catalogue."""
    if ident not in OWN or not available(ident):
        return None
    button = layout.operator(idname(ident), text=text, icon=icon)
    if button is not None:
        for name, value in values.items():
            setattr(button, name, value)
    return button


def numbers(layout):
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    return col


class MRELAY_UL_groom_steps(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        part = row.row(align=True)
        part.active = item.enabled
        part.label(text=props.TOOL[item.tool])
        part.label(text=item.lock or props.SIDES[item.side] + (item.group or "整头"))


class MRELAY_UL_groom_problems(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        split = row.split(factor=0.62)
        split.label(text=item.kind, icon="ERROR")
        split.label(text=item.lock)
        op(row, "groom.show", text="", index=index)


class MRELAY_UL_groom_groups(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.name)
        layout.prop(item, "layer", text="层次")


class MRELAY_PT_groom_add(bpy.types.Panel):
    bl_label = "添加操作"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 11

    def draw(self, context):
        grid = self.layout.grid_flow(columns=2, even_columns=True, align=True)
        for key in ("groom.add#" + spec["id"].lower() for spec in operators.OPS.values()):
            if key in ENTRIES:  # what is only for the agent has no button
                op(grid, key)


def _start(layout, state):
    row = layout.row()
    row.enabled = state.head is not None
    act(row, "groom.cap", "从一个低面数罩子开始", "MESH_UVSPHERE", look=False)
    layout.label(text=f"或从一个发型起头{'' if state.head else '：先在上面选好头'}")
    row = layout.row(align=True)
    row.enabled = state.head is not None
    for name in PRESETS:
        act(row, "groom.load_preset", name, name=name)


def _compare(layout, scene, state):
    """Which drawings the head is lined up with, and which locks follow a line in them."""
    header, body = layout.panel("mrelay_groom_views", default_closed=True)
    lined = look.calibrated(scene)
    header.label(text=f"对着设定图改 · {len(lined)} 个视图")
    if not body:
        return
    act(body, "groom.views", "重新标定设定图" if lined else "标定设定图", "IMAGE_REFERENCE")
    if lined:
        body.label(text="、".join(lined), icon="CHECKMARK")
        act(body, "groom.look", "出对照图", "IMAGE_DATA", names=True)
    if any(block.KEY in o for o in scene.objects):  # a hood that is made step by step
        row = body.row(align=True)
        act(row, "groom.finish", "加密一次", "MOD_SUBSURF", denser=1, look=False)
        act(row, "groom.finish", "弯处排密", "MOD_SIMPLEDEFORM", bends=1.0, tips=0.5, look=False)
        act(row, "groom.finish", "加厚", "MOD_SOLIDIFY", thick=0.06, look=False)
    step = look.traced(scene)
    followed = trace.load(step.traced) if step else {}
    for name in followed:
        row = body.row(align=True)
        row.label(text=name, icon="CURVE_PATH")
        act(row, "groom.trace", "", "X", lock=name, forget=True, look=False)
    if followed or any(s.get("seen") for g in sliders.groups_of(scene) for s in g.get("strands", [])):
        act(body, "groom.fit", "把发束对准画的线", "SNAP_ON")


def _groups(layout, scene, state):
    header, body = layout.panel("mrelay_groom_groups", default_closed=True)
    header.label(text=f"分组和参数 · {len(state.groups)}")
    if not body:
        return
    row = body.row()
    row.template_list("MRELAY_UL_groom_groups", "", state, "groups", state, "group", rows=3)
    side = row.column(align=True)
    act(side, "groom.add_group", "", "ADD")
    group = sliders.group_of(scene)
    if group is None:
        body.label(text="这组是识别来的，用下面的操作改形", icon="INFO")
        _start(body, state)
        return
    name = group["name"]
    act(side, "groom.duplicate", "", "DUPLICATE", group=name)
    act(side, "groom.flip", "", "MOD_MIRROR", group=name)
    act(side, "groom.delete", "", "REMOVE", group=name)
    row = body.row(align=True)
    if group["kind"] != "base":
        act(row, "groom.guide", "引导面", "MESH_GRID", group=name)
    if group["kind"] == "fill":
        act(row, "groom.convert", "转成手画", "GREASEPENCIL", group=name)
    elif group["kind"] == "draw":
        act(row, "groom.draw", "加一束", "GREASEPENCIL", group=name)
    hair = scene.mrelay_hair
    if group["kind"] != "base":
        numbers(body).prop_search(hair, "lock", state, "locks", icon="CURVES")
    for table, first, more in sliders.shown(scene, group):
        head, inside = body.panel(f"mrelay_groom_{table}", default_closed=table == "guide")
        head.label(text=sliders.NAMES[table])
        if not inside:
            continue
        col = numbers(inside)
        for key in first:
            col.prop(hair, f"{table}_{key}", slider=True)
        if more:
            head, rest = inside.panel(f"mrelay_groom_{table}_more", default_closed=True)
            head.label(text="更多")
            if rest:
                col = numbers(rest)
                for key in more:
                    col.prop(hair, f"{table}_{key}", slider=True)
    row = body.row(align=True)
    act(row, "groom.save_preset", "存发型", "FILE_TICK")
    act(row, "groom.merge", "合并减面", "MOD_DECIM")


def _stack(layout, state):
    row = layout.row()
    row.template_list("MRELAY_UL_groom_steps", "", state, "steps", state, "index", rows=4)
    side = row.column(align=True)
    if available("groom.add"):
        side.popover("MRELAY_PT_groom_add", text="", icon="ADD")
    op(side, "groom.remove", text="")
    side.separator()
    op(side, "groom.move#up", text="")
    op(side, "groom.move#down", text="")
    if not 0 <= state.index < len(state.steps):
        layout.label(text="还没有操作，用加号添加")
        return
    step = state.steps[state.index]
    spec = props.SPECS[props.TOOL[step.tool]]
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.active = step.enabled
    col.label(text=spec["text"])
    for key in spec["params"]:
        col.prop(step, props.slider(step.tool, key), slider=True)
    col.prop(step, "start", slider=True)
    col.prop_search(step, "group", state, "groups", icon="GROUP")
    row = col.row(align=True)
    row.prop_search(step, "lock", state, "locks", icon="CURVES")
    op(row, "groom.pick", text="")
    col.prop(step, "side", expand=True)
    if state.note:
        layout.label_multiline(text=state.note, icon="INFO", max_lines=4)


def _solve(layout, state):
    act(layout, "groom.repair", "自动修头发", "TOOL_SETTINGS")
    row = layout.row(align=True)
    act(row, "groom.check", "只检查", "VIEWZOOM")
    op(row, "groom.solve")
    row = layout.row(align=True)
    op(row, "groom.shape")
    op(row, "groom.apply")
    if state.state == "SHAPED" and not state.problems:
        layout.label(text="只变了形，还没解穿插", icon="INFO")
    elif state.state != "NONE" or state.problems:
        header, body = layout.panel("mrelay_groom_problems")
        header.label(text=f"检查结果 · {len(state.problems)}")
        if body and not state.problems:
            body.label(text="没有互穿、穿身体和拧面", icon="CHECKMARK")
        elif body:
            body.template_list("MRELAY_UL_groom_problems", "", state, "problems", state, "problem", rows=4)
            if 0 <= state.problem < len(state.problems):
                body.label_multiline(text=state.problems[state.problem].text, max_lines=2)
    row = layout.row(align=True)
    act(row, "groom.versus", "记下这一版", "BOOKMARKS", mark=True)
    act(row, "groom.versus", "和上一版比", "IMAGE_DATA", mark=False)


def _words(layout, context, state):
    """A sentence about the lock that was clicked, for the agent that comes next."""
    header, body = layout.panel("mrelay_groom_words")
    rows = words.load(state)
    header.label(text=f"对 Agent 说 · {len(rows)}")
    if not body:
        return
    body.label(text=f"点中的：{words.picked(context) or '整头'}", icon="EYEDROPPER")
    row = body.row(align=True)
    row.prop(state, "say", text="")
    act(row, "groom.tell", "", "ADD", text=state.say)
    for i, r in enumerate(rows):
        row = body.row(align=True)
        row.label(text=f"{r['lock'] or '整头'}：{r['text']}")
        act(row, "groom.tell", "", "CHECKMARK", done=i)


def _settings(layout, state):
    header, body = layout.panel("mrelay_groom_settings", default_closed=True)
    header.label(text="求解设置")
    if body:
        col = body.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(state, "gap")
        col.prop(state, "skin")
        col.prop(state, "live")
        body.label(text="从里到外的层次")
        body.template_list("MRELAY_UL_groom_groups", "", state, "groups", state, "group", rows=3)


class MRELAY_PT_production_groom(Child, bpy.types.Panel):
    bl_label = "头发"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "groom"):
            return
        state = context.scene.mrelay_groom
        col = numbers(layout)
        col.prop(state, "head")
        col.prop(state, "body")
        if not state.locks:
            layout.label(text="改现成的头发：选中头发网格再识别", icon="INFO")
            op(layout, "groom.adopt")
            _start(layout, state)
            result_line(layout, "groom")
            return
        row = layout.row(align=True)
        row.label(text=f"{len(state.locks)} 束 · {len(state.groups)} 组")
        op(row, "groom.adopt", text="", icon="FILE_REFRESH")
        _compare(layout, context.scene, state)
        _groups(layout, context.scene, state)
        _stack(layout, state)
        if live.busy(context.scene):
            layout.label(text="编辑模式里滑块不实时变形", icon="INFO")
        _solve(layout, state)
        _words(layout, context, state)
        _settings(layout, state)
        result_line(layout, "groom")


PANELS = (MRELAY_PT_production_groom, MRELAY_PT_groom_add)
_LISTS = (MRELAY_UL_groom_steps, MRELAY_UL_groom_problems, MRELAY_UL_groom_groups)


def register():
    for cls in _LISTS:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_LISTS):
        bpy.utils.unregister_class(cls)
