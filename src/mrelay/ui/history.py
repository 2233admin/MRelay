# SPDX-License-Identifier: GPL-3.0-only
"""Playback of how a figure was made, small: the picture of one moment at a time. The scene stays as it is
until asset.back is pressed; what is shown is kept here, in Python only."""

from __future__ import annotations

import bpy
import bpy.utils.previews
import numpy as np

from ..asset import moments, steps
from ..blender import operators, prefs
from ..vision import photo
from .common import Sidebar, op, result_line

BEAT = 1.0  # seconds to a moment
KEPT = 40  # pictures in memory
_shown = {"name": "", "at": None, "playing": False}  # at: place in the history, None for the newest
_read: dict = {}  # file of moments -> (stamp, rows)
_previews: list = []


def figures():
    """The assets with a history, the one worked on last first."""
    found = (prefs.project_root() / "assets").glob(f"*/{moments.FOLDER}/moments.jsonl")
    return [f.parents[1] for f in sorted(found, key=lambda f: -f.stat().st_mtime)]


def _rows(home):
    stamp = moments.stamp(home)
    if _read.get(home, ("",))[0] != stamp:
        rows = moments.read(home)
        _read[home] = stamp, moments.path(rows, moments.here(home, rows)["number"])
    return _read[home][1]


def now():
    """(folder of the figure, its moments, the place shown); None without any history."""
    homes = figures()
    if not homes:
        return None
    home = next((h for h in homes if h.name == _shown["name"]), homes[0])
    rows = _rows(home)
    at = len(rows) - 1 if _shown["at"] is None else min(_shown["at"], len(rows) - 1)
    return (home, rows, at) if rows else None


def _icon(home, row):
    """The front of the moment."""
    file = next((row["pictures"][k] for k in moments.KINDS if k in row.get("pictures", {})), None)
    path = home / moments.FOLDER / (file or "")
    if not path.is_file():
        return 0
    if not _previews:
        _previews.append(bpy.utils.previews.new())
    pictures, key = _previews[0], str(path)
    if key not in pictures:
        if len(pictures) >= KEPT:
            pictures.clear()
        sheet = photo.load(path)
        front = sheet[::-2, : sheet.shape[1] // 4 : 2].astype(np.float32)
        preview = pictures.new(key)
        preview.image_size = front.shape[1], front.shape[0]
        preview.image_pixels_float.foreach_set(front.ravel())
    return pictures[key].icon_id


def _beat():
    found = now()
    if not _shown["playing"] or found is None:
        return None
    _, rows, at = found
    if at >= len(rows) - 2:
        _shown.update(playing=False, at=None)
    else:
        _shown["at"] = at + 1
    operators.redraw_sidebars(bpy.context)
    return BEAT if _shown["playing"] else None


class MRELAY_OT_playback(bpy.types.Operator):
    bl_idname = "mrelay.playback"
    bl_label = "看建模回放"
    bl_description = "只换这里的图，不动场景"
    action: bpy.props.EnumProperty(
        items=(("PREV", "上一步", ""), ("PLAY", "播放", ""), ("NEXT", "下一步", ""), ("FIGURE", "换一个", ""))
    )
    figure: bpy.props.StringProperty()

    def execute(self, context):
        if self.action == "FIGURE":
            _shown.update(name=self.figure, at=None, playing=False)
        elif (found := now()) is None:
            return {"CANCELLED"}
        else:
            _, rows, at = found
            last = len(rows) - 1
            if self.action == "PLAY":
                playing = not _shown["playing"]
                _shown.update(playing=playing, at=0 if playing and at == last else at)
                if playing and not bpy.app.timers.is_registered(_beat):
                    bpy.app.timers.register(_beat, first_interval=BEAT)
            else:
                at = max(0, min(last, at + (1 if self.action == "NEXT" else -1)))
                _shown.update(playing=False, at=None if at == last else at)
        operators.redraw_sidebars(context)
        return {"FINISHED"}


class MRELAY_MT_figures(bpy.types.Menu):
    bl_label = "换一个"

    def draw(self, context):
        for home in figures()[:30]:
            button = self.layout.operator("mrelay.playback", text=home.name)
            button.action, button.figure = "FIGURE", home.name


class MRELAY_PT_production_history(Sidebar, bpy.types.Panel):
    bl_label = "建模回放"
    bl_parent_id = "MRELAY_PT_production"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout, found = self.layout, now()
        if found is None:
            layout.label(text="还没有存过的步", icon="INFO")
            return
        home, rows, at = found
        row = rows[at]
        layout.menu("MRELAY_MT_figures", text=home.name, icon="ARMATURE_DATA")
        if icon := _icon(home, row):
            layout.template_icon(icon, scale=9)
        what = {name: label for name, label, _ in steps.STEPS}.get(row.get("step"), "")
        layout.label(text=f"第 {row['number']} 步 / {rows[-1]['number']} · {what}")
        if row.get("note"):
            layout.label_multiline(text=row["note"], max_lines=2)
        line = layout.row(align=True)
        for action, icon in (
            ("PREV", "PREV_KEYFRAME"),
            ("PLAY", "PAUSE" if _shown["playing"] else "PLAY"),
            ("NEXT", "NEXT_KEYFRAME"),
        ):
            line.operator("mrelay.playback", text="", icon=icon).action = action
        op(line, "asset.back", name=home.name, number=row["number"])
        op(layout, "asset.watch", name=home.name)
        result_line(layout, "history")


PANELS = (MRELAY_PT_production_history,)


def register():
    bpy.utils.register_class(MRELAY_OT_playback)
    bpy.utils.register_class(MRELAY_MT_figures)


def unregister():
    if bpy.app.timers.is_registered(_beat):
        bpy.app.timers.unregister(_beat)
    _shown.update(name="", at=None, playing=False)
    _read.clear()
    bpy.utils.unregister_class(MRELAY_MT_figures)
    bpy.utils.unregister_class(MRELAY_OT_playback)
    while _previews:
        bpy.utils.previews.remove(_previews.pop())
