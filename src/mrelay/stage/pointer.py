# SPDX-License-Identifier: GPL-3.0-only
"""Plays an agent's builtin.run steps in a plain Blender window: the real cursor moves, Blender's search
and menus open, and the result settles in Adjust Last Operation. Needs `blender --enable-event-simulate`.

Runs on the MCP worker thread and hops to the main thread for each frame, so Blender keeps drawing.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Vector

from ..builtin import logic
from ..builtin import ops as builtin
from ..core.ops import Result

FRAME = 1 / 60
BUDGET = 100.0  # seconds; the MCP proxy gives up on a call after 130
NATURAL = 3.2  # seconds one step takes at normal pace
KEYS = {" ": "SPACE", "-": "MINUS", ".": "PERIOD", "/": "SLASH"}
DIGITS = ("ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")


class Pointer:
    def __init__(self, main: Callable[[Callable[[], Any]], Any], speed: float = 1.0):
        self.main, self.speed, self.pace, self.at = main, speed, 1.0, None

    def run(self, arguments: dict, invoke: Callable[[str, dict], Result]) -> Result:
        """Same outcome as one builtin.run call, one visible step at a time."""
        steps = logic.parse_steps(arguments["steps"])
        done: list[dict] = []
        objects: dict[str, Any] = {}
        used: dict[str, int] = {}
        began = time.monotonic()
        for index, (kind, step) in enumerate(steps):
            left = BUDGET - (time.monotonic() - began)
            self.pace = max(self.speed, (len(steps) - index) * NATURAL / max(left, 0.1))
            try:
                if left > 5:
                    self._act(kind, step)
            except Exception as error:  # the show must not change the outcome
                print("MRelay 演示跳过：", type(error).__name__, error, flush=True)
            result = invoke("builtin.run", {"steps": json.dumps([step])})
            for row in result.outputs.get("done", []):
                done.append({**row, "step": index})
            objects |= result.outputs.get("objects", {})
            for key, count in result.outputs.get("used", {}).items():
                used[key] = used.get(key, 0) + count
            if not result.ok:
                message = result.message.replace("第 0 步", f"第 {index} 步", 1)
                return Result(False, message, {"failed_step": index, "done": done, "objects": objects})
            self.main(_frame_scene)
            self.wait(0.5)
        self.main(lambda: bpy.context.workspace.status_text_set(None))
        warnings = sum("warning" in row for row in done)
        note = f"，其中 {warnings} 步没有效果" if warnings else ""
        return Result(True, f"{len(done)} 步完成{note}", {"done": done, "objects": objects, "used": used})

    # What each kind of step looks like

    def _act(self, kind: str, step: dict) -> None:
        self.main(lambda: _status(kind, step))
        if kind == "op":
            label = self.main(lambda: builtin._operator(step["op"]).get_rna_type().name)
            if step.get("on"):
                self.click_object(step["on"])
                self.main(lambda: _show_selection(step))
                self.wait(0.35)
            else:
                self.move(self.main(_view_center))
            self.search(label)
        elif kind in ("modifier", "asset"):
            self.click_object(step["on"])
            self.main(lambda: _tab("MODIFIER"))
            self.move(self.main(lambda: _editor("PROPERTIES", 0.45, 0.86)))
            name = step[kind] if kind == "asset" else self.main(lambda: _modifier_label(step["modifier"]))
            self.popup(lambda: bpy.ops.wm.call_menu(name="OBJECT_MT_modifier_add"), name)
        elif kind == "crease":
            self.click_object(step["on"])
        elif kind == "material":
            if step.get("on"):
                self.click_object(step["on"])
            self.main(lambda: _tab("MATERIAL"))
            self.move(self.main(lambda: _editor("PROPERTIES", 0.55, 0.6)))
        else:
            raw = step[kind]
            path = raw.get("verts") or raw.get("points")
            offset = Vector(step.get("at", (0, 0, 0)))
            stride = max(1, len(path) // 10)
            for point in path[::stride]:
                spot = self.main(lambda p=point: _project(offset + Vector(p)))
                if spot:
                    self.move(spot, 0.22)

    # Input

    def wait(self, seconds: float) -> None:
        time.sleep(seconds / self.pace)

    def move(self, target, seconds: float = 0.55) -> None:
        if target is None:
            return
        start = self.at or self.main(_view_center)
        frames = max(2, round(seconds / self.pace / FRAME))
        length = math.dist(start, target)
        bend = min(40.0, length * 0.08)  # hands travel in arcs
        for i in range(1, frames + 1):
            t = i / frames
            ease = t * t * t * (t * (6 * t - 15) + 10)
            side = math.sin(math.pi * ease) * bend
            nx, ny = ((target[1] - start[1]) / length, -(target[0] - start[0]) / length) if length else (0, 0)
            x = start[0] + (target[0] - start[0]) * ease + nx * side
            y = start[1] + (target[1] - start[1]) * ease + ny * side
            self.main(lambda x=x, y=y: _cursor(round(x), round(y)))
            time.sleep(FRAME)
        self.at = target

    def event(self, kind: str, value: str = "PRESS", text: str | None = None) -> None:
        x, y = self.at
        self.main(lambda: _simulate(kind, value, round(x), round(y), text))

    def tap(self, kind: str, text: str | None = None) -> None:
        self.event(kind, "PRESS", text)
        self.event(kind, "RELEASE")

    def click_object(self, on) -> None:
        name = on if isinstance(on, str) else on[-1]
        spot = self.main(lambda: _object_spot(name))
        if spot:
            self.move(spot)
            self.tap("LEFTMOUSE")
            self.wait(0.15)

    def search(self, label: str) -> None:
        self.popup(lambda: bpy.ops.wm.search_operator("INVOKE_DEFAULT"), label)

    def popup(self, open_it: Callable[[], Any], text: str) -> None:
        """Open a real popup, type into it, let it be read, close it. The step then runs with exact values."""
        if not bpy.app.use_event_simulate or self.at is None:
            return
        self.main(lambda: _in_view(open_it))
        self.wait(0.25)
        for char in text.lower():
            name = KEYS.get(char) or (DIGITS[int(char)] if char.isdigit() else char.upper())
            if char.isascii() and (char.isalnum() or char in KEYS):
                self.tap(name, char)
                self.wait(0.045)
        self.wait(0.6)
        for _ in range(2):
            self.tap("ESC")
        self.wait(0.1)


# Main thread only


def _window():
    return bpy.context.window_manager.windows[0]


def _area(kind: str):
    areas = [a for a in _window().screen.areas if a.type == kind]
    return max(areas, key=lambda a: a.width * a.height, default=None)


def _region(area):
    return next(r for r in area.regions if r.type == "WINDOW")


def _in_view(fn):
    area = _area("VIEW_3D")
    with bpy.context.temp_override(window=_window(), area=area, region=_region(area)):
        return fn()


def _frame_scene() -> None:
    """Ease the view toward everything that has been built, without touching the selection."""
    objects = [o for o in bpy.context.view_layer.objects if o.type in ("MESH", "CURVE") and o.visible_get()]
    corners = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    if not corners:
        return
    low = Vector(map(min, zip(*corners, strict=True)))
    high = Vector(map(max, zip(*corners, strict=True)))
    view = _area("VIEW_3D").spaces.active.region_3d
    view.view_location = view.view_location.lerp((low + high) / 2, 0.6)
    distance = max((high - low).length * 1.6, 0.05)
    view.view_distance += (distance - view.view_distance) * 0.6


def follow() -> float | None:
    """Preview: ease the watched view to the whole model after an edit."""
    global _steps
    if bpy.context.window_manager.windows and _area("VIEW_3D") is not None:
        _frame_scene()
        _steps += 1
        if _steps < 6:
            return 0.04
    _steps = 0
    return None


def _editor(kind: str, x: float, y: float):
    area = _area(kind)
    if area is None:
        return None
    region = _region(area)
    return region.x + region.width * x, region.y + region.height * y


def _view_center():
    return _editor("VIEW_3D", 0.42, 0.5)


def _project(point: Vector):
    area = _area("VIEW_3D")
    region = _region(area)
    spot = location_3d_to_region_2d(region, area.spaces.active.region_3d, point)
    if spot is None or not (0 < spot.x < region.width and 0 < spot.y < region.height):
        return None
    return region.x + spot.x, region.y + spot.y


def _object_spot(name: str):
    obj = bpy.context.view_layer.objects.get(name)
    if obj is None:
        return None
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return _project(sum(corners, Vector()) / 8)


def _cursor(x: int, y: int) -> None:
    window = _window()
    window.cursor_warp(x, y)
    if bpy.app.use_event_simulate:
        window.event_simulate(type="MOUSEMOVE", value="NOTHING", x=x, y=y)


def _simulate(kind: str, value: str, x: int, y: int, text: str | None) -> None:
    if bpy.app.use_event_simulate:
        extra = {"unicode": text} if text and value == "PRESS" else {}
        _window().event_simulate(type=kind, value=value, x=x, y=y, **extra)


def _tab(context: str) -> None:
    area = _area("PROPERTIES")
    if area is not None:
        with contextlib.suppress(TypeError):  # the active object has no such tab
            area.spaces.active.context = context


def _modifier_label(kind: str) -> str:
    items = bpy.types.Modifier.bl_rna.properties["type"].enum_items
    return items[kind.upper()].name


def _show_selection(step: dict) -> None:
    """Leave the part about to change highlighted in edit mode; the step enters and leaves the mode itself."""
    context = bpy.context
    if not step["op"].startswith(("mesh.", "uv.")) or step["op"].startswith("mesh.primitive"):
        return
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    objects = builtin._objects(context, step["on"])
    for obj in list(context.selected_objects):
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    context.view_layer.objects.active = objects[-1]
    bpy.ops.object.mode_set(mode="EDIT")
    for obj in objects:
        if obj.type == "MESH":
            builtin._select_elements(obj, step.get("select"))


def _status(kind: str, step: dict) -> None:
    target = step.get("on") or step.get("name") or ""
    names = target if isinstance(target, str) else "、".join(target)
    what = (
        step[kind]
        if isinstance(step[kind], str)
        else {"mesh": "网格", "curve": "曲线", "tube": "四边管", "crease": "折痕"}[kind]
    )
    bpy.context.workspace.status_text_set(f"{what}  {names}")


_clay = False
_steps = 0


def prepare(clay: bool = False) -> None:
    """A bare black Blender: no Studio, sidebar or splash, and the redo panel open.

    `clay` hides colors, so only form shows.
    """
    global _clay
    _clay = clay
    theme = Path(__file__).parent / "themes" / "Studio_Dark.xml"
    bpy.ops.script.execute_preset(filepath=str(theme), menu_idname="USERPREF_MT_interface_theme_presets")
    bpy.context.preferences.view.show_splash = False
    # At script time the window is not ready and changing its regions crashes Blender.
    bpy.app.timers.register(_tidy_viewports, first_interval=0.5)


def _tidy_viewports() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.show_region_ui = False
                space.shading.type, space.shading.color_type = "SOLID", "SINGLE" if _clay else "MATERIAL"
                if _clay:  # characters face -Y: watch them from the front, a little to the side
                    space.region_3d.view_rotation = Euler((1.4, 0, 0.4)).to_quaternion()
