# SPDX-License-Identifier: GPL-3.0-only
"""Viewport transport for the most recent recorded assembly in its owning window."""

import time
import bpy
from .. import automation as run


class Transport:
    def __init__(self):
        self.job = None
        self.original = None
        self.preview = None
        self.library = None
        self.index = None
        self.playing = False
        self.pending = None
        self.deadline = 0.0

    def bind(self, job):
        self.close()
        self.job = job

    @property
    def live(self):
        return self.job is not None and run.active is self.job

    @property
    def end(self):
        return len(self.job["snapshots"]) - 1 if self.job else -1

    @property
    def position(self):
        return self.end if self.index is None else self.index

    def release(self):
        lib, self.library = self.library, None
        self.preview = None
        if lib is not None:
            try:
                if not any(w.scene.library == lib for w in bpy.context.window_manager.windows):
                    bpy.data.libraries.remove(lib)
            except (RuntimeError, ReferenceError):
                pass

    def close(self):
        self.pending = None
        self.playing = False
        self.index = None
        if self.original is not None:
            try:
                win = self.job["window"]
                if win.scene == self.preview:
                    win.scene = self.original
            except (ReferenceError, RuntimeError):
                pass
        self.original = None
        self.release()
        if self.job:
            self.job.pop("reviewing", None)

    def seek(self, i):
        if self.end < 0:
            return
        i = min(self.end, max(0, i))
        if i == self.index:
            return
        win = self.job["window"]
        if self.original is None:
            self.original = win.scene
            if self.live:
                self.job["paused"] = True
                self.job["reviewing"] = True
                self.job["stage"].update(True)
        path = self.job["folder"] / "replay" / f"{i:04}.blend"
        name = self.job["snapshots"][i]["scene"]
        try:
            with bpy.data.libraries.load(str(path), link=True) as (src, dst):
                if name not in src.scenes:
                    raise ValueError("缺少场景快照")
                dst.scenes = [name]
            scene = dst.scenes[0]
            if not scene:
                raise ValueError("无法加载场景快照")
            win.scene = scene
            self.release()
            self.library = scene.library
            self.preview = scene
            self.index = i
            self.deadline = time.monotonic() + 0.55
            if i == self.end:
                self.playing = False
            run.redraw()
        except Exception:
            self.close()
            raise

    def action(self, key):
        self.pending = None
        if key == "again":
            if run.active or not self.job["plan"].get("assignments"):
                return
            self.close()
            ctx = bpy.context
            cfg = ctx.window_manager.mr_run
            st = ctx.window_manager.mr_studio
            previous = (cfg.isolated, cfg.usd, cfg.preview)
            try:
                cfg.isolated = True
                cfg.usd = cfg.preview = False
                st.team = st.demo = True
                region = next(r for r in ctx.area.regions if r.type == "WINDOW")
                with ctx.temp_override(region=region):
                    run.start(ctx, self.job["plan"], animate=True)
            finally:
                cfg.isolated, cfg.usd, cfg.preview = previous
        elif key == "back":
            self.close()
            if self.live:
                self.job["paused"] = False
                self.job["stage"].update(False)
        elif key == "play" and self.live and self.index is None:
            self.job["paused"] = not self.job["paused"]
            self.job["stage"].update(self.job["paused"])
        elif key == "play":
            if self.position == self.end:
                self.seek(0)
            self.playing = not self.playing
            self.deadline = time.monotonic() + 0.55
        elif key == "hide":
            self.close()
            self.job = None
        else:
            self.playing = False
            self.seek(0 if key == "first" else self.position + (-1 if key == "prev" else 1))
        if self.playing:
            arm()
        run.redraw()


player = Transport()


def pump():
    if not player.job:
        return None
    try:
        if player.pending is not None:
            i, player.pending = player.pending, None
            player.playing = False
            player.seek(i)
        if player.playing and time.monotonic() >= player.deadline:
            player.seek(player.position + 1)
        if player.playing:
            return 0.04
    except Exception as exc:
        player.close()
        bpy.context.window_manager.mr_run.status = str(exc)
    return None


def arm():
    if not bpy.app.timers.is_registered(pump):
        bpy.app.timers.register(pump, first_interval=0.025)


def get_step(self):
    return 100.0 * player.position / max(1, player.end) if player.job else 0.0


def set_step(self, value):
    if player.job and player.end > 0:
        player.pending = round(value * player.end / 100)
        arm()


class MR_OT_transport(bpy.types.Operator):
    bl_idname = "mrelay.transport"
    bl_label = "演示回放"
    action: bpy.props.StringProperty()

    @classmethod
    def description(cls, ctx, props):
        return dict(
            prev="上一步",
            first="回到开头",
            play="播放或暂停",
            next="下一步",
            back="返回制作场景",
            hide="收起回放条",
        ).get(props.action, "回放")

    def execute(self, ctx):
        if not player.job or ctx.window != player.job["window"]:
            return {"CANCELLED"}
        try:
            player.action(self.action)
        except Exception as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def header(self, ctx):
    j = player.job
    if not j or ctx.window != j["window"] or player.end < 0:
        return
    if not player.live and not player.preview and ctx.scene.name != j["scene"]:
        return
    width = ctx.area.width / max(0.5, ctx.preferences.system.ui_scale)
    row = self.layout.row(align=True)

    def button(key, icon, label=""):
        row.operator("mrelay.transport", text=label, icon=icon).action = key

    if width > 540:
        button("first", "REW")
    button("prev", "PREV_KEYFRAME")
    moving = player.playing or (player.live and player.index is None and not j["paused"])
    button("play", "PAUSE" if moving else "PLAY")
    button("next", "NEXT_KEYFRAME")
    title = f"{player.position + 1}/{player.end + 1}"
    if width > 550:
        slider = row.row(align=True)
        slider.ui_units_x = min(10, max(4, width / 125))
        slider.prop(
            ctx.window_manager,
            "mr_playhead",
            text="回看" if player.index is not None else "演示",
            slider=True,
        )
    row.label(text=title)
    if player.index is not None:
        button("back", "LOOP_BACK", "继续制作" if player.live else "返回场景")
    elif not player.live:
        if j["plan"].get("assignments") and width > 620:
            button("again", "FILE_REFRESH", "重新演示")
        button("hide", "X")
    self.layout.separator()


@bpy.app.handlers.persistent
def reset(*args):
    player.close()
    player.job = None


def register():
    bpy.utils.register_class(MR_OT_transport)
    bpy.types.WindowManager.mr_playhead = bpy.props.FloatProperty(
        min=0,
        max=100,
        subtype="PERCENTAGE",
        precision=0,
        get=get_step,
        set=set_step,
        options={"SKIP_SAVE"},
    )
    bpy.types.VIEW3D_HT_header.prepend(header)
    bpy.app.handlers.load_pre.append(reset)


def unregister():
    bpy.app.handlers.load_pre.remove(reset)
    if bpy.app.timers.is_registered(pump):
        bpy.app.timers.unregister(pump)
    reset()
    bpy.types.VIEW3D_HT_header.remove(header)
    del bpy.types.WindowManager.mr_playhead
    bpy.utils.unregister_class(MR_OT_transport)
