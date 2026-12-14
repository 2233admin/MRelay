# SPDX-License-Identifier: GPL-3.0-only
"""Replay viewer, run in its own Blender process. Playback state is Python-only; RNA changes in show()."""

import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
from logic import Timeline, frames

IDLE = None


class Viewer:
    def __init__(self, root):
        self.root = Path(root)
        self.frames = frames(self.root)
        labels = tuple(row["role"] for row in self.frames)
        self.timeline = Timeline((), labels, tuple(2.0 * i for i in range(len(labels))), len(labels) * 2.0)
        self.loaded = {}
        self.play = {}
        self.current = None
        self.practice = None

    def slot(self):
        return self.play[self.current]

    def show(self, index):
        index = max(0, min(index, len(self.frames) - 1))
        if index not in self.loaded:
            info = self.frames[index]
            with bpy.data.libraries.load(str(self.root / info["file"]), link=False) as (src, dst):
                if info["scene"] not in src.scenes:
                    raise ValueError("场景快照缺失")
                dst.scenes = [info["scene"]]
            self.loaded[index] = dst.scenes[0]
        scene = self.loaded[index]
        pointer = scene.as_pointer()
        self.current = pointer
        span = self.timeline.at(index + 1) - self.timeline.at(index)
        self.play[pointer] = {
            "index": index,
            "paused": self.play.get(pointer, {}).get("paused", False),
            "deadline": time.monotonic() + span,
        }
        window = bpy.context.window
        if window is not None:
            window.scene = scene
            for area in window.screen.areas:
                if area.type == "VIEW_3D" and scene.camera:
                    space = area.spaces.active
                    space.camera = scene.camera
                    space.region_3d.view_perspective = "CAMERA"
                    area.tag_redraw()

    def advance(self):
        """Timer callback. Returns the seconds until the next change, or None when idle."""
        if self.current is None:
            return IDLE
        slot = self.slot()
        if slot["paused"]:
            return IDLE
        remaining = slot["deadline"] - time.monotonic()
        if remaining > 0:
            return remaining
        if slot["index"] + 1 >= len(self.frames):
            slot["paused"] = True
            return IDLE
        self.show(slot["index"] + 1)
        return max(0.0, self.slot()["deadline"] - time.monotonic())


viewer = None


class Control(bpy.types.Operator):
    bl_idname = "mrelay.viewer_control"
    bl_label = "回放控制"
    action: bpy.props.IntProperty()

    def execute(self, ctx):
        slot = viewer.slot()
        if self.action == 2:
            slot["paused"] = True
            viewer.practice = max(1, slot["index"])
            viewer.show(viewer.practice - 1)
        elif self.action == 3:
            viewer.show(viewer.practice)
            viewer.practice = None
        elif self.action == -2:
            viewer.show(0)
            viewer.slot()["paused"] = False
        elif self.action == 0:
            slot["paused"] = not slot["paused"]
            slot["deadline"] = time.monotonic() + 2
        else:
            slot["paused"] = True
            viewer.show(slot["index"] + self.action)
        arm()
        return {"FINISHED"}


def header(self, ctx):
    row = self.layout.row(align=True)
    if viewer.practice is not None:
        row.label(text="练习 · " + viewer.timeline.clips[viewer.practice])
        row.operator("mrelay.viewer_control", text="查看这步结果").action = 3
        return
    slot = viewer.slot()
    row.label(text=f"回放  {slot['index'] + 1}/{len(viewer.frames)}  {viewer.timeline.clips[slot['index']]}")
    for action, icon in [
        (-2, "FILE_REFRESH"),
        (-1, "PREV_KEYFRAME"),
        (0, "PLAY" if slot["paused"] else "PAUSE"),
        (1, "NEXT_KEYFRAME"),
    ]:
        row.operator("mrelay.viewer_control", text="", icon=icon).action = action
    if len(viewer.frames) > 1:
        row.operator("mrelay.viewer_control", text="换我试试").action = 2


def arm():
    """Start the timer only while something can change; it stops itself when idle."""
    if not bpy.app.timers.is_registered(viewer.advance):
        bpy.app.timers.register(viewer.advance, first_interval=0.0)


def launch():
    viewer.show(0)
    bpy.utils.register_class(Control)
    bpy.types.VIEW3D_HT_header.prepend(header)
    keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.new(name="3D View", space_type="VIEW_3D")
    for key, action in [("LEFT_ARROW", -1), ("RIGHT_ARROW", 1), ("SPACE", 0)]:
        keymap.keymap_items.new(Control.bl_idname, key, "PRESS", head=True).properties.action = action
    arm()


if __name__ == "__main__":
    viewer = Viewer(sys.argv[sys.argv.index("--") + 1])
    bpy.context.preferences.view.show_splash = False
    bpy.app.timers.register(launch, first_interval=0.6)
