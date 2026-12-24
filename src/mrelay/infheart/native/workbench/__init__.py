# SPDX-License-Identifier: GPL-3.0-only
"""Viewport workbench. Only dragging the header holds a modal interaction."""

import bpy
from bpy.props import BoolProperty, StringProperty
from . import assets, transcript, view, skill_menu
from .floating_panel import FloatingPanelState
from .. import automation, crew, studio, conversation, scheduling


def field(wm):
    st = wm.mr_studio
    if st.section == "CHAT":
        return wm.mr_chat, "question", "输入消息"
    if st.section == "SKILLS":
        return wm.mrelay_skills, "query", "搜索技能"
    if automation.active or st.proposal or st.busy:
        return wm.mr_run, "change", "补充指令"
    return st, "brief", "制作目标"


def open_query(wm, prop: str, draft: str) -> bool:
    if prop not in ("question", "brief"):
        return False
    query = skill_menu.skill_query(draft, len(draft))
    if query is None:
        return False
    wm.mrelay_pick_query = query
    wm.mrelay_menu = "SKILLS"
    return True


def send(ctx):
    wm = ctx.window_manager
    st = wm.mr_studio
    owner, prop, _ = field(wm)
    if not getattr(owner, prop).strip():
        return bpy.ops.mrelay.workbench_edit("INVOKE_DEFAULT", submit=True)
    if open_query(wm, prop, getattr(owner, prop)):
        return {"FINISHED"}
    if prop == "question":
        return bpy.ops.mrelay.chat(mode="send")
    if prop == "change":
        return bpy.ops.mrelay.production(action="queue" if st.busy else "revise")
    if prop == "brief":
        return bpy.ops.mrelay.studio(action="plan")
    return {"FINISHED"}


class MR_OT_dispatch(bpy.types.Operator):
    bl_idname = "mrelay.dispatch"
    bl_label = "并排分工"
    common: StringProperty(name="镜头与灯光", maxlen=180)
    task1: StringProperty(maxlen=160)
    task2: StringProperty(maxlen=160)
    task3: StringProperty(maxlen=160)
    task4: StringProperty(maxlen=160)
    task5: StringProperty(maxlen=160)
    task6: StringProperty(maxlen=160)

    @classmethod
    def poll(cls, ctx):
        st = ctx.window_manager.mr_studio
        return not (st.busy or st.proposal or automation.active)

    def invoke(self, ctx, event):
        brief = ctx.window_manager.mr_studio.brief
        first, _, self.common = brief.partition("\n")
        tasks = first[5:].split("|") if first.startswith("并排分工：") else [first]
        if (
            len(tasks) > 6
            or any(len(task) > 160 for task in tasks)
            or len(brief.partition("\n")[2]) > 180
        ):
            self.report({"WARNING"}, "请先缩短当前目标，再分派")
            return {"CANCELLED"}
        for i, task in enumerate(tasks, 1):
            setattr(self, f"task{i}", task.strip())
        return ctx.window_manager.invoke_props_dialog(self, width=480, confirm_text="填入规划")

    def draw(self, ctx):
        self.layout.label(text="填写 2 至 6 个主体，按 X 轴从左到右排列")
        for i in range(1, 7):
            self.layout.prop(self, f"task{i}", text=f"建模 {i}")
        self.layout.prop(self, "common")

    def execute(self, ctx):
        items = [getattr(self, f"task{i}").strip() for i in range(1, 7)]
        if sum(bool(v) for v in items) < 2 or any("|" in v or "\n" in v for v in items):
            self.report({"WARNING"}, "每行一个目标，至少两项，内容中请勿包含竖线")
            return {"CANCELLED"}
        st = ctx.window_manager.mr_studio
        st.team = True
        st.recipient = "all"
        st.section = "PLAN"
        st.brief = ("并排分工：" + "|".join(filter(None, items)) + "\n" + self.common.strip()).strip()
        return {"FINISHED"}


class MR_OT_edit(bpy.types.Operator):
    bl_idname = "mrelay.workbench_edit"
    bl_label = "编辑"
    submit: BoolProperty()
    prop: StringProperty()
    filtering: BoolProperty(options={"SKIP_SAVE"})

    def target(self, wm):
        if self.filtering:
            return wm, "mrelay_pick_query", "搜索技能"
        return field(wm)

    def invoke(self, ctx, event):
        owner, self.prop, title = self.target(ctx.window_manager)
        self.old = getattr(owner, self.prop)
        return ctx.window_manager.invoke_props_dialog(
            self, width=480, title=title, confirm_text="发送" if self.submit else "确定"
        )

    def draw(self, ctx):
        owner, prop, _ = self.target(ctx.window_manager)
        if prop == self.prop:
            self.layout.activate_init = True
            self.layout.prop(owner, prop, text="")

    def cancel(self, ctx):
        owner, prop, _ = self.target(ctx.window_manager)
        if prop == self.prop:
            setattr(owner, prop, self.old)

    def execute(self, ctx):
        wm = ctx.window_manager
        owner, prop, _ = self.target(wm)
        if prop == self.prop and not self.filtering:
            value = getattr(owner, prop)
            if open_query(wm, prop, value):
                return {"FINISHED"}
            wm.mrelay_menu = ""
            if self.submit and value.strip():
                return send(ctx)
        return {"FINISHED"}


class MR_OT_tools(bpy.types.Operator):
    bl_idname = "mrelay.workbench_tools"
    bl_label = "MRelay 0.1"
    mode: StringProperty()

    def invoke(self, ctx, event):
        return ctx.window_manager.invoke_popup(self, width=460)

    def execute(self, ctx):
        return {"FINISHED"}

    def draw(self, ctx):
        wm = ctx.window_manager
        st = wm.mr_studio
        ui = self.layout
        if self.mode == "toolbox" or self.mode.startswith("panel:"):
            from .. import (
                modeling,
                shots,
                passes,
                usd_io,
                board,
                generation,
                composition,
                assistant_tools,
                align,
                layout_tools,
                texture,
                imaging,
                interaction,
                mcp,
                MR_PT_panel,
            )

            panels = [
                modeling.MRELAY_PT_modeling,
                shots.MR_PT_shots,
                studio.MR_PT_picture_model,
                board.MR_PT_sheet,
                generation.MR_PT_generation,
                passes.MR_PT_passes,
                usd_io.MR_PT_usd,
                composition.MR_PT_stage,
                assistant_tools.MR_PT_tools,
                align.MRELAY_PT_alignment,
                layout_tools.MRELAY_PT_layout,
                usd_io.packages.MR_PT_packages,
                texture.MR_PT_texture,
                imaging.MR_PT_image,
                board.MR_PT_spaces,
                board.MR_PT_notes,
                board.MR_PT_views,
                interaction.MR_PT_demo,
                mcp.ui.MR_PT_mcp,
                MR_PT_panel,
            ]
            if self.mode == "toolbox":
                grid = ui.grid_flow(columns=2, even_columns=True, align=False)
                grid.operator_context = "INVOKE_DEFAULT"
                for i, panel in enumerate(panels):
                    grid.operator(
                        "mrelay.workbench_tools",
                        text="项目与任务" if panel is MR_PT_panel else panel.bl_label,
                    ).mode = "panel:" + str(i)
            else:
                panel = panels[int(self.mode.split(":")[1])]
                ui.label(text=panel.bl_label)
                panel.draw(self, ctx)
        elif self.mode == "library":
            from ..skills.ui import draw_library

            ui.label(text="角色、指令集、团队与工作流")
            draw_library(ui, ctx)
        elif self.mode == "zoom":
            ui.prop(st, "panel_zoom", slider=True)
            ui.prop(st, "spacing")
        elif self.mode == "recipient":
            ui.prop(st, "recipient", expand=True)
        elif st.section == "TIMER":
            scheduling.MR_PT_schedule.draw(self, ctx)
        elif st.section == "CHAT":
            conversation.MRCHAT_PT_conversation.draw(self, ctx)
        elif st.section == "SKILLS":
            from ..skills.ui import MR_PT_skills

            MR_PT_skills.draw(self, ctx)
        else:
            cfg = wm.mr_run
            if not st.proposal and not automation.active:
                ui.label(text="批准后的制作与交付")
                for key in ("isolated", "usd", "preview"):
                    ui.prop(cfg, key)
            if st.skill:
                ui.operator("mrelay.studio", text="取消所选技能").action = "clear_skill"
            automation.controls(ui, ctx)
            from ..automation import replay

            if replay.MR_PT_replay.poll(ctx):
                ui.operator("mrelay.replay")


def press(ctx, state, key):
    wm = ctx.window_manager
    st = wm.mr_studio
    ui = wm.mrelay_skills

    def tools(mode="details"):
        bpy.ops.mrelay.workbench_tools("INVOKE_DEFAULT", mode=mode)

    def visible(index, quick=False):
        if quick:
            if wm.mrelay_menu != "SKILLS" or st.section not in ("CHAT", "PLAN"):
                return False
        elif st.section != "SKILLS" or wm.mrelay_menu:
            return False
        rows = skill_menu.page_rows(wm, state.page)[0]
        return any(i == index for i, _ in rows)

    if key=="delivery:open":
        if wm.mr_run.destination:
            bpy.ops.wm.path_open(filepath=wm.mr_run.destination)
    elif key.startswith("asset:"):
        assets.press(ctx, state, key)
    elif key.startswith("log:"):
        transcript.press(ctx, state, key)
    elif key.startswith("panel:"):
        tools(key)
    elif key == "bench":
        wm.mrelay_menu = ""
        if state.compact:
            state.show_assets = True
            state.drawer = not state.drawer
        else:
            state.drawer = False
            state.show_assets = not state.show_assets
    elif key == "picker":
        state.page = 0
        wm.mrelay_pick_query = ""
        wm.mrelay_menu = "" if wm.mrelay_menu == "SKILLS" else "SKILLS"
    elif key == "filter-pick":
        state.page = 0
        bpy.ops.mrelay.workbench_edit("INVOKE_DEFAULT", filtering=True)
    elif key.startswith("pick:"):
        i = int(key.split(":")[1])
        if visible(i, quick=True):
            owner, prop, _ = field(wm)
            selected = ui.catalog[i].key
            if prop == "brief":
                st.skill = selected
                if open_query(wm, prop, st.brief):
                    st.brief = ""
            elif prop == "question":
                owner.question = skill_menu.with_skill(owner.question, selected)
            wm.mrelay_menu = ""
    elif key == "unpick":
        if st.section == "CHAT":
            wm.mr_chat.question = skill_menu.without_skill(wm.mr_chat.question)
        else:
            st.skill = ""
    elif key == "dispatch":
        wm.mrelay_menu = ""
        bpy.ops.mrelay.dispatch("INVOKE_DEFAULT")
    elif key == "modes":
        wm.mrelay_menu = "" if wm.mrelay_menu == "MODES" else "MODES"
    elif key.startswith("rate:"):
        speed = key.split(":")[1]
        if speed in crew.SPEEDS and st.demo:
            st.speed = speed
    elif key == "dismiss":
        wm.mrelay_menu = ""
    elif key == "close":
        wm.mrelay_menu = ""
        st.floating = False
    elif key == "min":
        wm.mrelay_menu = ""
        if getattr(state, "drawer", False):
            state.drawer = False
            state.small = False
        else:
            state.small = not state.small
    elif key.startswith("tab:"):
        wm.mrelay_menu = ""
        st.section = key.split(":")[1]
        state.page = 0
    elif key in ("team", "demo"):
        if not st.busy and not st.proposal and not automation.active:
            setattr(st, key, not getattr(st, key))
    elif key == "speed":
        st.speed = crew.SPEEDS[(crew.SPEEDS.index(st.speed) + 1) % len(crew.SPEEDS)]
    elif key.startswith("role:"):
        role = key.split(":")[1]
        st.recipient = "all" if st.recipient == role else role
    elif key in ("input", "search"):
        if automation.active and key == "input":
            automation.active["paused"] = True
        state.page = 0
        bpy.ops.mrelay.workbench_edit("INVOKE_DEFAULT")
    elif key == "send":
        send(ctx)
    elif key in ("pause", "stop", "discard"):
        bpy.ops.mrelay.production(action=key)
    elif key in ("brief", "new", "cancel"):
        bpy.ops.mrelay.chat(mode=key)
    elif key == "scene":
        wm.mr_chat.scene_info = not wm.mr_chat.scene_info
    elif key in ("prev", "next"):
        _, page, pages, _ = skill_menu.page_rows(wm, state.page)
        state.page = max(0, min(pages - 1, page + (1 if key == "next" else -1)))
        if state.page != page and st.section == "SKILLS" and not wm.mrelay_menu:
            rows = skill_menu.page_rows(wm, state.page)[0]
            if rows:
                ui.selected = rows[0][0]
    elif key.startswith("skill:"):
        i = int(key.split(":")[1])
        if visible(i):
            ui.selected = i
    elif key in ("action", "link", "use"):
        if visible(ui.selected):
            if key == "action":
                from ..skills.actions import available

                selected = ui.catalog[ui.selected].key
                if available(selected):
                    bpy.ops.mrelay.skill_action("INVOKE_DEFAULT", key=selected)
            else:
                bpy.ops.mrelay.skills(action="PLAN" if key == "link" else "USE")
    elif key == "reload":
        state.page = 0
        bpy.ops.mrelay.skills(action="RELOAD")
    elif key == "history":
        if st.section == "CHAT":
            bpy.ops.mrelay.chat(mode="all")
        else:
            st.section = "PLAN"
            bpy.ops.mrelay.production(action="history")
        tools()
    elif key == "result":
        from pathlib import Path

        bpy.ops.wm.path_open(filepath=str(Path(ui.last_file).parent))
    elif key in ("details", "timer", "zoom", "recipient", "toolbox", "library"):
        tools(key)
    if ctx.area:
        ctx.area.tag_redraw()


_rectangles = {}
_bounds = {}


def viewport_bounds(ctx):
    """Return the unobstructed scene rect in Blender region coordinates."""
    region = ctx.region
    full = (0, 0, region.width, region.height)
    if not ctx.window_manager.mr_studio.floating or not getattr(ctx.space_data, "show_gizmo", False):
        return full
    return _bounds.get(region.as_pointer()) or full


def covers(ctx, event):
    if not ctx.window_manager.mr_studio.floating or not getattr(ctx.space_data, "show_gizmo", False):
        return False
    if not ctx.region:
        return False
    px, py = event.mouse_region_x, event.mouse_region_y
    return any(
        x <= px <= x + w and y <= py <= y + h
        for x, y, w, h in _rectangles.get(ctx.region.as_pointer(), ())
    )


class MR_GT_workspace(bpy.types.Gizmo):
    bl_idname = "MR_GT_workspace"
    __slots__ = (
        "area",
        "region",
        "small",
        "page",
        "pos",
        "origin",
        "hits",
        "hover",
        "drag",
        "start",
        "drawer",
        "show_assets",
        "compact",
        "bounds",
    )

    def setup(self):
        self.small = False
        self.drawer = self.compact = False
        self.show_assets = True
        self.bounds = None
        self.pos = None
        self.page = 0
        self.hits = []
        self.hover = ""
        self.drag = FloatingPanelState()
        self.use_draw_modal = True
        self.use_draw_hover = False
        self.use_event_handle_all = True

    def draw(self, ctx):
        self.area = ctx.area
        self.region = ctx.region
        view.draw(self)
        region = ctx.region.as_pointer()
        if len(_bounds) > 64 and region not in _bounds:
            _bounds.clear()
            _rectangles.clear()
        _rectangles[region] = tuple(hit[:4] for hit in self.hits)
        _bounds[region] = self.bounds

    def test_select(self, ctx, location):
        x, y = location
        key = next(
            (k for a, b, w, h, k in reversed(self.hits) if a <= x <= a + w and b <= y <= b + h), ""
        )
        if self.hover != key:
            self.hover = key
            if ctx.area:
                ctx.area.tag_redraw()
        return 0 if key else -1

    def invoke(self, ctx, event):
        self.test_select(ctx, (event.mouse_region_x, event.mouse_region_y))
        if self.hover == "drag":
            self.drag.drag_press = (event.mouse_x, event.mouse_y)
            self.start = self.origin
            self.drag.dragging = True
            return {"RUNNING_MODAL"}
        if self.hover:
            press(ctx, self, self.hover)
        return {"FINISHED"}

    def modal(self, ctx, event, tweak):
        if event.type == "ESC":
            self.pos = self.start
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            return {"FINISHED"}
        if event.type == "MOUSEMOVE":
            x, y = self.drag.drag_press
            self.pos = (self.start[0] + event.mouse_x - x, self.start[1] + event.mouse_y - y)
            if ctx.area:
                ctx.area.tag_redraw()
        return {"RUNNING_MODAL"}


class MR_GGT_workspace(bpy.types.GizmoGroup):
    bl_idname = "MR_GGT_workspace"
    bl_label = "MRelay"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"PERSISTENT", "SHOW_MODAL_ALL"}

    @classmethod
    def poll(cls, ctx):
        st = getattr(ctx.window_manager, "mr_studio", None)
        return st and st.floating and ctx.region.width > 400 and ctx.region.height > 300

    def setup(self, ctx):
        self.gizmos.new(MR_GT_workspace.bl_idname)


classes = (MR_OT_dispatch, MR_OT_edit, MR_OT_tools)
if not __package__.rsplit('.', 1)[0].endswith('.native'):
    classes += (MR_GT_workspace, MR_GGT_workspace)


def register():
    bpy.types.WindowManager.mrelay_menu = StringProperty(options={"SKIP_SAVE"})
    bpy.types.WindowManager.mrelay_pick_query = StringProperty(options={"SKIP_SAVE"})
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    assets.clear()
    view.canvas.clear()
    _rectangles.clear()
    _bounds.clear()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.WindowManager.mrelay_pick_query
    del bpy.types.WindowManager.mrelay_menu
