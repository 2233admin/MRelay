"""大师运镜 in the viewport: the frame and its slate, the shutter and its photo, the takeover note and "Back to my
view" at the end. The run's progress is the top task bar's; no frame repeats it.

The frame (``director_frame``) is one of: letterbox bars, thin viewfinder corners with the slate in the top-left one,
a vignette, a theme-accent edge, or the slate pill alone. ``director_frame_scope`` decides where it is drawn: around
the whole 3D view (the bars and vignette under the panels, the accent edge as a thin ring on top that Blender's
header and toolbar regions continue), or around the free view between them (``frame_area``). The slate and the left
corners keep right of the heroes' avatar column. A run that stopped before it finished gets no closing: its slate
reads 「■ 已中断」 for two seconds while the frame fades.

Reads ``app.camera_director`` (``gui/camera_director.py``); drawing never moves the view or touches Blender data.
The bars, slate, flash and caption sit behind the Studio's windows; the photo (``director_photo``) flies over them
to the chat. It is the Agent's own clean capture (``agent/visibility/photo_slot.py``), else the view redrawn
without overlays, cropped to the shot's subject and area-filtered to twice its size on screen. A clean capture
skips the whole Studio draw, so nothing here lands in the Agent's own screenshots.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from time import monotonic
from typing import TYPE_CHECKING, Callable

import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import numpy
from ....image_io import oiio
from slimgui import imgui

from ..agent.visibility.director import COMPLETED, DIRECTOR
from ..agent.visibility.photo_slot import PHOTOS, Photo, area_resize, subject_crop
from ..agent.visibility.quest import QUEST
from ..agent.ui import task_style
from ..agent.ui.task_line import fraction as quest_fraction
from ..agent.visibility.safe_text import safe_phrase
from ..assets.paths import app_temp_dir
from ..gui import effects_policy
from ..gui.app.themes import Theme, get_theme
from ..gui.camera_director import (CORNER_INSET, FRAMES, frame_area, SLATE_PAD, SLATE_PX, ease, letterbox_height, slate_band,
                                   slate_corner, subject_points)
from ..local_references.scene import capture_clean_viewport
from ..gui.scene_focus import _safe_area
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface, scene_button, scene_button_width, scene_label, scene_label_width
from ..gui.tooltip import request_item_tooltip
from ..gui.typography import CAPTION
from ..gui.texture import TexturePool
from ..gui.window_bounds import get_scene_content_rect, get_viewport_safe_rect
from ..gui.task_status_text import task_state_text
from ..task_status import WORKING
from ...i18n import _T
from ...i18n.translations.camera_director import CONTEXT as DIRECTOR_TCTX
from ...logger import logger

if TYPE_CHECKING:
    from ..agent.visibility.director import Shot
    from ..panels.app import AIStudio

# The slate's camera button: its label and icon size (logical px).
CHIP_PX = 15.
CHIP_ICON = 11.

_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)

SHOT_WORDS = {
    "observe": "Observe", "think": "Think", "act": "Act", "shot": "Screenshot", "wait": "Waiting", "tour": "Tour",
    "reveal": "Reveal", "replay": "Replay",
}
# Seconds: the frame slides in/out, the flash, the polaroid's grow, hold and flight.
BARS = .5
FLASH = .35
POLAROID_GROW = .35
POLAROID_HOLD = 1.1
POLAROID_FLY = .7
# The photo waits this long for the Agent's own clean capture before it redraws the view itself, and gives up after
# PHOTO_GIVE_UP; a capture this much older than the shutter still counts (the tool may finish first).
PHOTO_WAIT = 1.2
PHOTO_GIVE_UP = 4.
PHOTO_EARLY = 1.5
# The photo's texture is this many times its size on screen, shrunk from the capture with an area filter.
PHOTO_SUPERSAMPLE = 2.
# After a run stopped before it finished, the slate says so this long (its last .4 s fading).
STOPPED_HOLD = 2.
# Stopped statuses the slate does not mention: the user stopped it themself.
QUIET_STOPS = frozenset({"cancelled"})
# Frame pieces (UI units): the corners' longest leg, their line and rounding; the vignette's reach (share of the
# stage) and darkness; the accent edge's line and glow rings; the progress line; the slate pill's widest share.
CORNER_LEG = 56.
CORNER_LINE = 3.
CORNER_ROUND = 9.
VIGNETTE_REACH = (.16, .22)
VIGNETTE_DARK = .55
# The vignette's corners: this much more darkness on top of the side bands.
VIGNETTE_CORNER = .45
# Blender regions that draw over the Studio's canvas; the accent edge continues across them.
CHROME_REGIONS = ("HEADER", "TOOL_HEADER", "TOOLS", "UI")
EDGE_LINE = 3.
EDGE_GLOW = 4
# The slate and the corners keep this far right of the heroes' avatar column (UI units).
RAIL_GAP = 12.
SLATE_ROOM = .62


def _photo_temp_root() -> Path:
    """Where the redrawn photo is written for a moment (removed at once)."""
    root = app_temp_dir("director_photo")
    root.mkdir(parents=True, exist_ok=True)
    return root


@dataclass(frozen=True)
class _Rect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


def _col(r: float, g: float, b: float, a: float) -> int:
    return imgui.get_color_u32((r, g, b, max(0., min(1., a))))


@dataclass
class _Polaroid:
    texture: int
    aspect: float
    started: float
    caption: str = ""
    clock: str = ""
    # The texture's pixels, the crop of the capture it was shrunk from, and its width on screen in pixels.
    size: tuple[int, int] = (0, 0)
    crop: tuple[int, int] = (0, 0)
    shown: float = 0.


@dataclass
class _PhotoWait:
    """A shutter waiting for its picture: when it fired, the shot it took, and whether the view redraw was asked."""

    at: float
    shot: Shot
    clock: str
    redraw: bool = False


@dataclass
class EndAction:
    """A button beside "Back to my view" (the film export adds one)."""

    key: str
    label: str
    run: Callable[[], None]
    tooltip: str = ""
    enabled: bool = True


class DirectorOverlay:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._bars = 0.
        # The frame drawn (kept while it fades out) and the theme accent, cached on the theme's identity.
        self._frame = "CORNERS"
        self._theme: Theme | None = None
        self._accent = (1., 1., 1.)
        self._clock = monotonic()
        self._shutter_take = -1
        self._shutter_at = -10.
        self._polaroid: _Polaroid | None = None
        self._photo_wait: _PhotoWait | None = None
        self._photo_used = -1.
        self._directing_since = 0.
        self._clock_text = "00:00"
        # The accent edge as Blender's own header and toolbar regions continue it (they draw over the Studio).
        self._chrome_edge: tuple | None = None
        self._chrome_handlers: list = []
        self._was_directing = False
        self.end_actions: list[Callable[[], tuple[EndAction, ...]]] = []
        self.control_rects: dict[str, tuple] = {}
        # The slate's top-left on screen, kept for the demo's task bar (it stands there too); None until drawn.
        self.slate_origin: tuple[float, float] | None = None
        self.debug_snapshot: dict = {}
        self.polaroid_error = ""
        # Where the slate drew the running task's ring (x, y, w, h) and when: the corner ring stays away
        # while the slate carries the progress, and the start card flies into it.
        self.slate_ring: tuple[tuple[float, float, float, float], float] | None = None

    def close(self) -> None:
        self._drop_polaroid()
        self._photo_wait = None
        self._chrome_edge = None
        for region_type, handle in self._chrome_handlers:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handle, region_type)
            except (ValueError, RuntimeError):
                continue
        self._chrome_handlers.clear()
        self.end_actions.clear()

    # Drawing -------------------------------------------------------------------------------------------------
    def draw(self) -> None:
        camera = self.app.__dict__.get("camera_director")
        if camera is None:
            return
        now = monotonic()
        dt, self._clock = max(0., now - self._clock), now
        directing = camera.directing
        if directing and not self._was_directing:
            self._directing_since = now
        self._was_directing = directing
        reduced = effects_policy.reduced_motion()
        frame = camera.frame if camera.frame in FRAMES else "CORNERS"
        cinematic = directing and camera.intensity == "CINEMATIC" and frame != "OFF"
        if cinematic:
            self._frame = frame
        frame = self._frame
        target = 1. if cinematic else 0.
        if reduced:
            self._bars = target
        else:
            step = dt / BARS
            self._bars = min(target, self._bars + step) if target > self._bars else max(target, self._bars - step)
        app = self.app
        unit = header_unit(app.screen_scale)
        width, height = float(app.screen_width), float(app.screen_height)
        safe = self._stage(width, height)
        full = frame_area(frame, camera.frame_scope) == "full"
        area, cover = self._workspace(width, height) if full else (safe, 0.)
        rail = self._rail_right(safe)
        # Where the slate stands; the demo's task bar takes the same place (one bar at top-left).
        corner = slate_corner(frame)
        self.slate_origin = (self._slate_left(safe, unit, rail) + corner[0] * unit, safe.y_min + corner[1] * unit)
        presence = app.__dict__.get("agent_presence")
        task_bar = presence is not None and getattr(presence.demo, "task_bar_shown", False)
        back, front = imgui.get_background_draw_list(), imgui.get_foreground_draw_list()
        shot = camera.shot
        snapshot: dict = {"directing": directing, "bars": round(self._bars, 3),
                          "frame": frame if self._bars > 0. else "",
                          "shot": shot.kind if shot is not None else "", "take": shot.take if shot else 0,
                          "area": "full" if full else "stage",
                          "frame_rect": [round(area.x_min, 1), round(area.y_min, 1), round(area.x_max, 1),
                                         round(area.y_max, 1)]}
        self.control_rects = {}
        animating = 0. < self._bars < 1.
        shown = ease(self._bars)
        # The bars' height counts from what shows: a workspace bar starts under Blender's header.
        full_bar = letterbox_height(area.y_max - area.y_min - cover, unit)
        bar = full_bar * shown if frame == "BARS" else 0.
        edge = frame == "EDGE" and full and shown > .004
        if shown > .004:
            # The workspace edge is a thin ring on top of everything (the panels keep clear of the window's rim).
            ring = self._area_rect(width, height) if edge else area
            self._draw_frame(front if edge else back, frame, shown, ring, unit, bar, rail if not full else None, cover,
                             glow=2 if edge else EDGE_GLOW)
            snapshot["frame_rect"] = [round(ring.x_min, 1), round(ring.y_min, 1), round(ring.x_max, 1),
                                      round(ring.y_max, 1)]
        self._continue_edge(edge, shown, unit, animating)
        if task_bar:
            # The heroes' task bar holds the camera's button while they build; its own slate waits.
            snapshot["slate"] = None
        elif directing and shot is not None and shown > .6:
            if frame == "BARS" and not full:
                self._draw_slate(back, shot, now, unit, safe, bar, rail)
            else:
                # Under a workspace-wide top bar when it reaches into the free view.
                below = area.y_min + cover + bar - safe.y_min if frame == "BARS" else 0.
                snapshot["slate"] = self._draw_slate_pill(back, shot, now, unit, safe, frame,
                                                          min(1., (shown - .6) / .4), rail, max(0., below))
        elif not directing:
            stopped = self._stopped_alpha(now, frame)
            if stopped > 0.:
                animating = True
                snapshot["stopped"] = self._draw_stopped_pill(back, unit, safe, frame, stopped, rail)
                snapshot["stopped_word"] = self._stopped_word
        band = slate_band(frame, safe.y_max - safe.y_min, unit) * shown
        photo_mode = camera.photo
        if directing and shot is not None and shot.kind == "shot" and shot.take != self._shutter_take:
            self._shutter_take = shot.take
            if photo_mode != "OFF":
                self._shutter_at = now
            if photo_mode == "PHOTO":
                self._drop_polaroid()
                self._photo_wait = _PhotoWait(now, shot, self._clock_text)
        if self._photo_wait is not None:
            animating = True
            self._develop_photo(now, unit, width)
        since = now - self._shutter_at
        if directing and since < FLASH + .8 and not reduced:
            animating = True
            self._draw_shutter(back, since, unit, safe)
        polaroid = self._polaroid
        if polaroid is not None:
            snapshot["photo"] = {"texture": bool(polaroid.texture), "caption": polaroid.caption,
                                 "size": list(polaroid.size), "crop": list(polaroid.crop),
                                 "shown": round(polaroid.shown, 1)}
            animating = self._draw_polaroid(front, now, unit, width, height) or animating
        snapshot["camera"] = camera.camera_state if directing else ""
        if directing:
            # 运镜暂停 / 运镜已停 live in the slate itself (``_camera_words``); no note pops up at the top.
            snapshot["camera_words"] = list(self._camera_words("", "", ""))[::2] if camera.taken_over else []
        if not (directing and camera.taken_over) and camera.can_go_home and not self._ceremony_has_buttons():
            self._draw_end(camera, unit, safe, band, snapshot)
        self.debug_snapshot = snapshot
        if directing or animating:
            app._tag_host_redraw()

    def _stage(self, width: float, height: float) -> _Rect:
        """The free part of the 3D view (Studio coordinates): where the camera frames, between the panels."""
        context = self.app.context
        try:
            x1, y1, x2, y2 = _safe_area(self.app, context)
            sx, sy = width / max(1., context.region.width), height / max(1., context.region.height)
            return _Rect(x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            safe = get_scene_content_rect(self.app)
            return _Rect(safe.x_min, safe.y_min, safe.x_max, safe.y_max)

    def _workspace(self, width: float, height: float) -> tuple[_Rect, float]:
        """The whole 3D view (Studio coordinates): the window region under the panels and Blender's own header and
        toolbar, and how much of its top Blender's header covers."""
        app = self.app
        try:
            view = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
            cover = max(0., float(view.y_min))
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            cover = 0.
        return _Rect(0., 0., width, height), cover

    def _rail_right(self, safe: _Rect) -> float | None:
        """The right edge of the heroes' avatar column when it stands at the free view's left, else None."""
        rail = self.app.__dict__.get("hero_squad_rail")
        rect = rail.window_rect if rail is not None and rail.avatar_rects else None
        if not rect or rect[2] <= 0. or rect[0] > safe.x_min + (safe.x_max - safe.x_min) * .3:
            return None
        return rect[0] + rect[2]

    def _font(self):
        return self.app.font_manager.bold_font

    def _text(self, dl, text: str, size: float, pos: tuple[float, float], color: int) -> float:
        font = self._font()
        imgui.push_font(font, size)
        try:
            text_width = imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()
        dl.add_text(font, size, pos, color, text)
        return text_width

    def _text_width(self, text: str, size: float) -> float:
        imgui.push_font(self._font(), size)
        try:
            return imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()

    # Frame ---------------------------------------------------------------------------------------------------
    def _accent_rgb(self) -> tuple[float, float, float]:
        theme = get_theme()
        if theme is not self._theme:
            self._theme, self._accent = theme, tuple(theme.palette.accent[:3])
        return self._accent

    def _draw_frame(self, dl, frame: str, shown: float, safe, unit: float, bar: float, rail: float | None,
                    cover: float = 0., *, glow: int = EDGE_GLOW) -> None:
        x1, y1, x2, y2 = safe.x_min, safe.y_min, safe.x_max, safe.y_max
        if frame == "BARS":
            if bar > .5:
                black = _col(0., 0., 0., .94)
                # The top bar runs on under Blender's header (``cover``) so the part that shows is ``bar`` tall.
                dl.add_rect_filled((x1, y1), (x2, y1 + cover + bar), black)
                dl.add_rect_filled((x1, y2 - bar), (x2, y2), black)
        elif frame == "CORNERS":
            self._draw_corners(dl, shown, safe, unit, rail)
        elif frame == "VIGNETTE":
            # Darker toward the edges: two soft bands per side (their corners overlap into a rounder falloff), and
            # the corners one step darker still, so the gaps between the panels show it.
            reach_x, reach_y = (x2 - x1) * VIGNETTE_REACH[0], (y2 - y1) * VIGNETTE_REACH[1]
            clear = _col(0., 0., 0., 0.)
            for share, dark in ((1., .6), (.45, .5)):
                dx, dy = reach_x * share, reach_y * share
                edge = _col(0., 0., 0., VIGNETTE_DARK * dark * shown)
                dl.add_rect_filled_multi_color((x1, y1), (x2, y1 + dy), edge, edge, clear, clear)
                dl.add_rect_filled_multi_color((x1, y2 - dy), (x2, y2), clear, clear, edge, edge)
                dl.add_rect_filled_multi_color((x1, y1), (x1 + dx, y2), edge, clear, clear, edge)
                dl.add_rect_filled_multi_color((x2 - dx, y1), (x2, y2), clear, edge, edge, clear)
            corner = _col(0., 0., 0., VIGNETTE_DARK * VIGNETTE_CORNER * shown)
            cx, cy = reach_x * 1.4, reach_y * 1.4
            dl.add_rect_filled_multi_color((x1, y1), (x1 + cx, y1 + cy), corner, clear, clear, clear)
            dl.add_rect_filled_multi_color((x2 - cx, y1), (x2, y1 + cy), clear, corner, clear, clear)
            dl.add_rect_filled_multi_color((x2 - cx, y2 - cy), (x2, y2), clear, clear, corner, clear)
            dl.add_rect_filled_multi_color((x1, y2 - cy), (x1 + cx, y2), clear, clear, clear, corner)
        elif frame == "EDGE":
            r, g, b = self._accent_rgb()
            line = EDGE_LINE * unit
            rounding = 6. * unit
            half = line * .5
            dl.add_rect((x1 + half, y1 + half), (x2 - half, y2 - half), _col(r, g, b, .95 * shown), rounding,
                        thickness=line)
            for ring in range(1, glow + 1):
                inset = half + line * ring
                dl.add_rect((x1 + inset, y1 + inset), (x2 - inset, y2 - inset),
                            _col(r, g, b, .26 / ring * shown), rounding, thickness=line)

    def _area_rect(self, width: float, height: float) -> _Rect:
        """The 3D view's whole editor area in Studio coordinates (it can reach past the Studio's own region, under
        Blender's header): the accent edge runs around it."""
        context = self.app.context
        try:
            area, region = context.area, context.region
            px = region.width / max(1., width)
            left = (area.x - region.x) / px
            top = (region.y + region.height - area.y - area.height) / px
            return _Rect(left, top, left + area.width / px, top + area.height / px)
        except (AttributeError, ReferenceError, RuntimeError, ZeroDivisionError):
            return _Rect(0., 0., width, height)

    def _continue_edge(self, edge: bool, shown: float, unit: float, animating: bool) -> None:
        """Hand the accent edge to Blender's header and toolbar regions, which draw over the Studio: they draw the
        same ring (``_draw_chrome_edge``) while it shows. Their redraw is asked only when the ring changes."""
        state = None
        context = self.app.context
        try:
            area, region = context.area, context.region
            if edge:
                px = region.width / max(1., float(self.app.screen_width))
                state = (area.as_pointer(), (area.x, area.y, area.width, area.height), max(1., EDGE_LINE * unit * px),
                         self._accent_rgb(), round(shown, 3))
                self._ensure_chrome_handlers()
            if state != self._chrome_edge:
                self._chrome_edge = state
                area.tag_redraw()
        except (AttributeError, ReferenceError, RuntimeError):
            self._chrome_edge = None

    def _ensure_chrome_handlers(self) -> None:
        if self._chrome_handlers:
            return
        for region_type in CHROME_REGIONS:
            try:
                handle = bpy.types.SpaceView3D.draw_handler_add(self._draw_chrome_edge, (), region_type, "POST_PIXEL")
            except (TypeError, ValueError, RuntimeError):
                continue
            self._chrome_handlers.append((region_type, handle))

    def _draw_chrome_edge(self) -> None:
        """Blender's header or toolbar region of the directed 3D view: its part of the accent ring."""
        state = self._chrome_edge
        if state is None:
            return
        context = bpy.context
        area, region = context.area, context.region
        if area is None or region is None or area.as_pointer() != state[0]:
            return
        (x, y, w, h), line, (r, g, b), shown = state[1], state[2], state[3], state[4]
        left, bottom = x - region.x, y - region.y
        right, top = left + w, bottom + h
        vertices: list[tuple[float, float]] = []
        colors: list[tuple[float, float, float, float]] = []
        for ring, alpha in ((0, .95), (1, .26), (2, .13)):
            inset, width = line * ring, line
            outer = (left + inset, bottom + inset, right - inset, top - inset)
            inner = (outer[0] + width, outer[1] + width, outer[2] - width, outer[3] - width)
            color = (r, g, b, alpha * shown)
            for x0, y0, x1, y1 in ((outer[0], outer[1], outer[2], inner[1]), (outer[0], inner[3], outer[2], outer[3]),
                                   (outer[0], inner[1], inner[0], inner[3]), (inner[2], inner[1], outer[2], inner[3])):
                vertices.extend(((x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)))
                colors.extend((color,) * 6)
        shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        batch = batch_for_shader(shader, "TRIS", {"pos": vertices, "color": colors})
        gpu.state.blend_set("ALPHA")
        try:
            batch.draw(shader)
        finally:
            gpu.state.blend_set("NONE")

    def _draw_corners(self, dl, shown: float, safe, unit: float, rail: float | None) -> None:
        """Four thin rounded viewfinder brackets; they close in from outside as the frame comes. The left ones stand
        right of the heroes' avatar column."""
        inset = CORNER_INSET * unit - (1. - shown) * 24. * unit
        left = max(safe.x_min, rail + RAIL_GAP * unit - CORNER_INSET * unit) if rail is not None else safe.x_min
        x1, y1, x2, y2 = left + inset, safe.y_min + inset, safe.x_max - inset, safe.y_max - inset
        leg = min(CORNER_LEG * unit, (x2 - x1) * .12, (y2 - y1) * .12)
        radius = min(CORNER_ROUND * unit, leg * .5)
        if leg <= radius:
            return
        half_pi = math.pi * .5
        corners = (((x1, y1 + leg), (x1 + radius, y1 + radius), math.pi, (x1 + leg, y1)),
                   ((x2 - leg, y1), (x2 - radius, y1 + radius), -half_pi, (x2, y1 + leg)),
                   ((x2, y2 - leg), (x2 - radius, y2 - radius), 0., (x2 - leg, y2)),
                   ((x1 + leg, y2), (x1 + radius, y2 - radius), half_pi, (x1, y2 - leg)))
        # A soft dark line under the white one keeps the brackets visible over a bright scene.
        for color, width in ((_col(0., 0., 0., .28 * shown), CORNER_LINE * 2.2 * unit),
                             (_col(1., 1., 1., .9 * shown), CORNER_LINE * unit)):
            for start, centre, angle, end in corners:
                dl.path_clear()
                dl.path_line_to(start)
                dl.path_arc_to(centre, radius, angle, angle + half_pi, 8)
                dl.path_line_to(end)
                dl.path_stroke(color, 0, width)

    # Slate ---------------------------------------------------------------------------------------------------
    def _slate_words(self, shot, now: float) -> tuple[str, str, str]:
        """What the camera does now, for whom (and the wait), the running time."""
        # The Agent thinking reads 工作中, the task's own word everywhere while it runs.
        word = (task_state_text(WORKING) if shot.kind not in SHOT_WORDS or shot.kind == "think"
                else _T(SHOT_WORDS[shot.kind], DIRECTOR_TCTX))
        details = []
        if shot.name:
            details.append(shot.name)
        if shot.caption:
            details.append(shot.caption)
        elif shot.kind in {"wait", "tour"} and shot.subject.point is not None:
            seconds = int(max(0., now - shot.started))
            details.append(_T("Waiting {time}", DIRECTOR_TCTX).format(time=f"{seconds // 60:02d}:{seconds % 60:02d}"))
        elapsed = int(now - self._directing_since)
        self._clock_text = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
        return word, " · ".join(details), self._clock_text

    def _recording(self) -> bool:
        film = self.app.__dict__.get("director_film")
        return film is not None and film.recording

    def _fit_text(self, text: str, size: float, room: float) -> str:
        while text and self._text_width(text, size) > room:
            text = text[:-2] + "…" if len(text) > 4 else ""
        return text

    def _draw_rec(self, dl, now: float, x: float, y: float, size: float, unit: float, alpha: float) -> float:
        """REC only while 一键成片 really records the take; returns its width."""
        blink = .55 + .45 * math.cos((now - self._directing_since) * math.pi)
        dl.add_circle_filled((x + 6 * unit, y + size * .55), 6 * unit, _col(.95, .22, .22, blink * alpha))
        return 20 * unit + self._text(dl, "REC", size, (x + 20 * unit, y), _col(1., 1., 1., .95 * alpha)) + 12 * unit

    def _slate_left(self, safe, unit: float, rail: float | None) -> float:
        """Where the slate's room starts: the free view's left, or right of the heroes' avatar column."""
        if rail is None:
            return safe.x_min
        return max(safe.x_min, rail + RAIL_GAP * unit - CORNER_INSET * unit)

    def _draw_slate(self, dl, shot, now: float, unit: float, safe, bar: float, rail: float | None) -> None:
        """The top bar: REC while filming, what the camera does now (and for whom), the running time."""
        size = SLATE_PX * unit
        left, right = self._slate_left(safe, unit, rail) + 18 * unit, safe.x_max - 18 * unit
        y = safe.y_min + (bar - size) * .5
        x = left
        if self._recording():
            x += self._draw_rec(dl, now, x, y, size, unit, 1.) + 2 * unit
        word, details, clock = self._camera_words(*self._slate_words(shot, now))
        state, chip_label = self._camera_chip_words()
        clock_width = self._text_width(clock, size)
        chip = chip_label and bar > 20 * unit
        chip_w = self._camera_chip_width(chip_label, unit) if chip else 0.
        # The camera button follows the words (not the bar's far end); the clock keeps the right end.
        room = right - clock_width - 16 * unit - (chip_w + 14 * unit if chip else 0.)
        if room - x > self._text_width(word, size):
            x += self._text(dl, word, size, (x, y), _col(1., .82, .2, .6) if state == "stopped" else _col(1., .82, .2, .95))
            text = self._fit_text(" · " + details if details else "", size, room - x)
            if text:
                x += self._text(dl, text, size, (x, y), _col(1., 1., 1., .9))
        if chip:
            chip_h = min(26 * unit, bar - 8 * unit)
            self._camera_chip(state, chip_label, (x + 14 * unit, safe.y_min + (bar - chip_h) * .5), (chip_w, chip_h),
                              unit, 1.)
        self._text(dl, clock, size, (right - clock_width, y), _col(1., 1., 1., .7))

    def _draw_slate_pill(self, dl, shot, now: float, unit: float, safe, frame: str, alpha: float,
                         rail: float | None, below: float = 0.) -> list[float]:
        """The slate as one pill at the free view's top-left, right of the heroes' avatar column (inside the
        viewfinder corner): REC while filming, what the camera does now and for whom, the running time."""
        size, pad, gap = SLATE_PX * unit, SLATE_PAD * unit, 12 * unit
        left, top = slate_corner(frame)
        x, y = self._slate_left(safe, unit, rail) + left * unit, safe.y_min + top * unit + below
        room = (safe.x_max - x) * SLATE_ROOM
        word, details, clock = self._camera_words(*self._slate_words(shot, now))
        state, chip_label = self._camera_chip_words()
        stopped = state == "stopped"
        rec = 20 * unit + self._text_width("REC", size) + 12 * unit if self._recording() else 0.
        share = self._slate_share()
        percent = f"{round(share * 100)}%" if share is not None else ""
        ring_r = 7 * unit
        ring_w = (gap + 1 + gap * .8 + ring_r * 2 + 6 * unit + self._text_width(percent, size)) if percent else 0.
        height = size + pad * 2
        # The camera button closes the pill on the right, inset like a button in a bar.
        chip_inset = 4.5 * unit
        chip_w = self._camera_chip_width(chip_label, unit) if chip_label else 0.
        chip_room = (gap + 1 + gap * .8 + chip_w + chip_inset - pad) if chip_label else 0.
        fixed = pad * 2 + rec + self._text_width(word, size) + gap + self._text_width(clock, size) + ring_w + chip_room
        details = self._fit_text(details, size, room - fixed - gap) if details else ""
        width = fixed + (gap + self._text_width(details, size) if details else 0.)
        dl.add_rect_filled((x, y), (x + width, y + height), _col(.02, .02, .03, .58 * alpha), height * .5)
        cursor, text_y = x + pad, y + pad
        if rec:
            cursor += self._draw_rec(dl, now, cursor, text_y, size, unit, alpha)
        word_color = _col(1., .82, .2, .6 * alpha) if stopped else _col(1., .82, .2, .95 * alpha)
        cursor += self._text(dl, word, size, (cursor, text_y), word_color) + gap
        if details:
            cursor += self._text(dl, details, size, (cursor, text_y), _col(1., 1., 1., .92 * alpha)) + gap
        clock_ink = _col(1., 1., 1., .92 * alpha) if state == "paused" else _col(1., 1., 1., .7 * alpha)
        cursor += self._text(dl, clock, size, (cursor, text_y), clock_ink)
        if percent:
            # R2: the running task's ring and percentage join the slate (the corner ring stays away).
            cursor += gap
            dl.add_line((cursor, y + height * .28), (cursor, y + height * .72), _col(1., 1., 1., .2 * alpha),
                        max(1., unit))
            cursor += 1 + gap * .8
            center = (cursor + ring_r, y + height * .5)
            task_style.ring(dl, center, ring_r, share, unit, alpha=alpha,
                            spin=None if share > 0. or effects_policy.reduced_motion() else now)
            ring_x = cursor
            cursor += ring_r * 2 + 6 * unit
            cursor += self._text(dl, percent, size, (cursor, text_y), _col(1., 1., 1., .92 * alpha))
            self.slate_ring = ((ring_x - gap * .5, y, cursor - ring_x + gap * .5, height), monotonic())
        if chip_label:
            cursor += gap
            dl.add_line((cursor, y + height * .28), (cursor, y + height * .72), _col(1., 1., 1., .2 * alpha),
                        max(1., unit))
            chip_x = x + width - chip_inset - chip_w
            self._camera_chip(state, chip_label, (chip_x, y + chip_inset), (chip_w, height - chip_inset * 2), unit,
                              alpha)
        return [round(x, 1), round(y, 1), round(width, 1), round(height, 1)]

    # The slate's camera button -------------------------------------------------------------------------------
    def _camera_words(self, word: str, details: str, clock: str) -> tuple[str, str, str]:
        """The slate's words with the camera paused (运镜暂停 · N 秒后继续 in place of the clock) or stopped for the
        run (运镜已停); everything about the camera stays in the slate, nothing pops up at the top."""
        camera = self.app.__dict__.get("camera_director")
        state = getattr(camera, "camera_state", "running") if camera is not None else ""
        if state == "stopped":
            return _T("Camera stopped", DIRECTOR_TCTX), "", clock
        if state == "paused":
            left = max(1, math.ceil(camera.takeover_left))
            return (_T("Camera paused", DIRECTOR_TCTX), "",
                    _T("{seconds} s to go", DIRECTOR_TCTX).format(seconds=left))
        return word, details, clock

    def _camera_chip_words(self) -> tuple[str, str]:
        """The camera button's state and label: ■ 停止运镜 while it films, ▶ 继续运镜 N while it waits for the
        user who moved the view, ▶ 开始运镜 once stopped for the run."""
        camera = self.app.__dict__.get("camera_director")
        state = getattr(camera, "camera_state", "running") if camera is not None else ""
        if state == "stopped":
            return state, _T("Start camera", DIRECTOR_TCTX)
        if state == "paused":
            return state, _T("Continue camera", DIRECTOR_TCTX)
        return state, _T("Stop camera", DIRECTOR_TCTX) if state else ""

    def _camera_chip_width(self, label: str, unit: float) -> float:
        return 12 * unit + CHIP_ICON * unit + 7 * unit + self._text_width(label, CHIP_PX * unit) + 12 * unit

    def _camera_chip(self, state: str, label: str, pos: tuple[float, float], size: tuple[float, float],
                     unit: float, alpha: float) -> None:
        """The button itself, in a small window of its own so it takes the click (the pill is background)."""
        camera = self.app.__dict__.get("camera_director")
        if camera is None:
            return
        (x, y), (w, h) = pos, size
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1., w), max(1., h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##CameraDirectorSlateCamera", False, _FLAGS):
                self._publish("scene:camera-director")
                imgui.set_cursor_screen_pos((x, y))
                clicked = imgui.invisible_button("##CameraDirectorSlateCamera:toggle", (max(1., w), max(1., h)))
                hovered = imgui.is_item_hovered()
                self.control_rects["camera_toggle"] = (tuple(imgui.get_item_rect_min()),
                                                       tuple(imgui.get_item_rect_max()))
                dl = imgui.get_window_draw_list()
                lit = state != "running"
                if lit:
                    dl.add_rect_filled((x, y), (x + w, y + h), _col(.208, .188, .357, (1. if hovered else .92) * alpha),
                                       9 * unit)
                    dl.add_rect((x, y), (x + w, y + h), _col(.29, .263, .627, alpha), 9 * unit, 0, max(1., unit))
                else:
                    dl.add_rect_filled((x, y), (x + w, y + h), _col(1., 1., 1., (.125 if hovered else .07) * alpha),
                                       9 * unit)
                icon = CHIP_ICON * unit
                ix, iy = x + 12 * unit, y + (h - icon) * .5
                ink = _col(.914, .914, .925, alpha)
                if lit:
                    dl.add_triangle_filled((ix + icon * .08, iy), (ix + icon, iy + icon * .5), (ix + icon * .08, iy + icon),
                                           ink)
                else:
                    dl.add_rect_filled((ix, iy), (ix + icon, iy + icon), ink, 2 * unit)
                text_size = CHIP_PX * unit
                cursor = ix + icon + 7 * unit
                text_y = y + (h - text_size) * .5
                self._text(dl, label, text_size, (cursor, text_y), _col(.925, .925, .937, alpha))
                if hovered:
                    request_item_tooltip(_T("Stop the camera for this run", DIRECTOR_TCTX) if state == "running"
                                         else _T("The camera films again from here", DIRECTOR_TCTX))
                if clicked:
                    if state == "running":
                        camera.stop_for_run()
                    else:
                        camera.hand_back_now()
                    self.app._tag_host_redraw()
            imgui.end()
        finally:
            imgui.pop_style_var()

    @staticmethod
    def _slate_share() -> float | None:
        """How far the newest running task is (its objectives, as the tracker counts them); None without one."""
        running = QUEST.running()
        return quest_fraction(running[-1]) if running else None

    def _stopped_alpha(self, now: float, frame: str) -> float:
        """How much the "Interrupted" slate shows: a run that stopped before it finished says so for
        ``STOPPED_HOLD`` seconds, its last .4 s fading; a run the user stopped, and no frame, say nothing."""
        status, at = DIRECTOR.last_end()
        if not status or status in COMPLETED or status in QUIET_STOPS or frame == "OFF" or not at:
            return 0.
        since = now - at
        if since < 0. or since >= STOPPED_HOLD:
            return 0.
        return min(1., (STOPPED_HOLD - since) / .4)

    def _draw_stopped_pill(self, dl, unit: float, safe, frame: str, alpha: float, rail: float | None) -> list[float]:
        """The slate's pill where it stood, now 「■ 已中断」 in red with the time the run had run; a run whose turn
        ended with work left says 「还差 N 项」 in amber (the chat card offers 继续完成)."""
        size, pad, gap = SLATE_PX * unit, SLATE_PAD * unit, 12 * unit
        left, top = slate_corner(frame)
        x, y = self._slate_left(safe, unit, rail) + left * unit, safe.y_min + top * unit
        ceremony = self.app.__dict__.get("ceremony")
        reason, count = getattr(ceremony, "last_stop", ("", 0))
        unfinished = reason == "unfinished" and count > 0
        word = (_T("{count} left", DIRECTOR_TCTX).format(count=count) if unfinished
                else _T("■ Interrupted", DIRECTOR_TCTX))
        clock = self._clock_text
        width = pad * 2 + self._text_width(word, size) + gap + self._text_width(clock, size)
        height = size + pad * 2
        back, ink = (((.24, .15, .02), (1., .76, .32)) if unfinished else ((.22, .03, .04), (1., .5, .48)))
        dl.add_rect_filled((x, y), (x + width, y + height), _col(*back, .78 * alpha), height * .5)
        cursor = x + pad + self._text(dl, word, size, (x + pad, y + pad), _col(*ink, alpha)) + gap
        self._text(dl, clock, size, (cursor, y + pad), _col(1., 1., 1., .75 * alpha))
        self._stopped_word = word
        return [round(x, 1), round(y, 1), round(width, 1), round(height, 1)]

    def _draw_shutter(self, dl, since: float, unit: float, safe) -> None:
        x1, y1, x2, y2 = safe.x_min, safe.y_min, safe.x_max, safe.y_max
        if since < FLASH:
            dl.add_rect_filled((x1, y1), (x2, y2), _col(1., 1., 1., .55 * (1. - since / FLASH)))
        cx, cy = (x1 + x2) * .5, (y1 + y2) * .5
        shrink = 1. - .12 * ease(since / .5)
        w, h = (x2 - x1) * .34 * shrink, (y2 - y1) * .34 * shrink
        fade = max(0., 1. - max(0., since - .6) / .55)
        color = _col(1., 1., 1., .9 * fade)
        leg = 26 * unit
        thick = 3 * unit
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = (cx + sx * w * .5, cy + sy * h * .5)
                dl.add_line(corner, (corner[0] - sx * leg, corner[1]), color, thick)
                dl.add_line(corner, (corner[0], corner[1] - sy * leg), color, thick)
        if .08 < since < 1.0:
            size = 30 * unit
            word = _T("Click!", DIRECTOR_TCTX)
            self._text(dl, word, size, (cx + w * .5 - self._text_width(word, size), cy - h * .5 - size - 10 * unit),
                       _col(1., 1., 1., fade))

    # Photo ---------------------------------------------------------------------------------------------------
    def _develop_photo(self, now: float, unit: float, width: float) -> None:
        """The shutter's picture: the Agent's own clean capture when it arrives, else the view redrawn without
        overlays (``_redraw_photo``, outside drawing), cropped to what the shot looks at and area-filtered down."""
        wait = self._photo_wait
        if wait is None:
            return
        photo = PHOTOS.latest(wait.at - PHOTO_EARLY)
        if photo is not None and photo.at > self._photo_used:
            self._photo_wait = None
            self._photo_used = photo.at
            self._show_photo(photo, wait, now, unit, width)
            return
        since = now - wait.at
        if since > PHOTO_GIVE_UP:
            self._photo_wait = None
        elif since > PHOTO_WAIT and not wait.redraw:
            wait.redraw = True
            context = self.app.context
            try:
                place = (context.window, context.area, context.region)
            except (AttributeError, ReferenceError):
                return
            bpy.app.timers.register(lambda: self._redraw_photo(*place), first_interval=0.)

    @staticmethod
    def _redraw_photo(window: bpy.types.Window, area: bpy.types.Area, region: bpy.types.Region) -> None:
        """Draw the view again without overlays, gizmos or the Studio and publish it as the photo."""
        try:
            with tempfile.TemporaryDirectory(dir=_photo_temp_root()) as folder:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    path = capture_clean_viewport(bpy.context, folder)
                pixels = oiio.ImageBuf(path).get_pixels(oiio.UINT8)
            if pixels is None:
                return
            PHOTOS.publish(numpy.asarray(pixels), [tuple(row) for row in region.data.perspective_matrix])
        except (OSError, ReferenceError, RuntimeError, ValueError, AttributeError) as error:
            logger.debug("The director photo could not redraw the view: %r", error)

    def _show_photo(self, photo: Photo, wait: _PhotoWait, now: float, unit: float, width: float) -> None:
        shot = wait.shot
        points = subject_points(shot.subject) if not shot.subject.empty else []
        x0, y0, x1, y1 = subject_crop(photo.size, photo.perspective, points)
        pixels = photo.pixels[y0:y1, x0:x1]
        name = safe_phrase(shot.subject.objects[0], limit=28) if shot.subject.objects and (x1 - x0) < photo.size[0] else ""
        caption = (_T("The Agent looked at {name}", DIRECTOR_TCTX).format(name=name) if name
                   else _T("The Agent looked at the scene", DIRECTOR_TCTX))
        try:
            region = self.app.context.region
            px = region.width / max(1., float(self.app.screen_width))
        except (AttributeError, ReferenceError):
            px = 1.
        shown_w = self._picture_width(width, unit) * px * PHOTO_SUPERSAMPLE
        h, w = pixels.shape[:2]
        scale = min(1., shown_w / max(1, w))
        small = area_resize(pixels, round(w * scale), round(h * scale))
        th, tw = small.shape[:2]
        try:
            buffer = gpu.types.Buffer("FLOAT", (th, tw, 4))
            # GPU rows run bottom-up; the photo is opaque.
            data = numpy.asarray(buffer)
            data[...] = small[::-1].astype(numpy.float32) / 255.
            data[..., 3] = 1.
            texture = gpu.types.GPUTexture((tw, th), format="RGBA8", data=buffer)
        except (TypeError, ValueError, RuntimeError) as error:
            self.polaroid_error = repr(error)
            return
        texture_id = id(texture)
        TexturePool.TEXTURE_ID_MAP[texture_id] = texture
        self._drop_polaroid()
        self._polaroid = _Polaroid(texture_id, tw / th, now, caption, wait.clock, (tw, th), (w, h),
                                   shown_w / PHOTO_SUPERSAMPLE)

    def _drop_polaroid(self) -> None:
        polaroid, self._polaroid = self._polaroid, None
        if polaroid is not None and polaroid.texture:
            TexturePool.TEXTURE_ID_MAP.pop(polaroid.texture, None)

    def _chat_target(self, width: float, height: float, unit: float) -> tuple[float, float]:
        shell = self.app.studio_shell
        rect = shell.win_rect
        if rect[2] > 0 and rect[3] > 0:
            return rect[0] + rect[2] * .5, rect[1] + rect[3] * .72
        return 90 * unit, height - 120 * unit

    @staticmethod
    def _picture_width(width: float, unit: float) -> float:
        return min(width * .3, 520 * unit)

    def _draw_polaroid(self, dl, now: float, unit: float, width: float, height: float) -> bool:
        """The photo as a white card with one caption line: it grows in level (no tilt), holds, then flies to the
        chat."""
        polaroid = self._polaroid
        t = now - polaroid.started
        total = POLAROID_GROW + POLAROID_HOLD + POLAROID_FLY
        if t >= total:
            self._drop_polaroid()
            return False
        cx, cy = width * .5, height * .46
        scale_value = .8 + .2 * ease(t / POLAROID_GROW)
        alpha = min(1., t / .12)
        if t > POLAROID_GROW + POLAROID_HOLD:
            fly = ease((t - POLAROID_GROW - POLAROID_HOLD) / POLAROID_FLY)
            tx, ty = self._chat_target(width, height, unit)
            cx, cy = cx + (tx - cx) * fly, cy + (ty - cy) * fly - math.sin(fly * math.pi) * 60 * unit
            scale_value *= 1. - .78 * fly
            alpha *= 1. - max(0., fly - .75) / .25
        pw = self._picture_width(width, unit) * scale_value
        ph = pw / max(.2, polaroid.aspect)
        border = 10 * unit * scale_value
        strip = 34 * unit * scale_value
        frame_w, frame_h = pw + border * 2, ph + border + strip
        left, top = cx - frame_w * .5, cy - frame_h * .5
        rounding = 10 * unit * scale_value
        shadow = 10 * unit * scale_value
        dl.add_rect_filled((left + shadow * .3, top + shadow), (left + frame_w + shadow * .3, top + frame_h + shadow),
                           _col(0., 0., 0., .32 * alpha), rounding)
        dl.add_rect_filled((left, top), (left + frame_w, top + frame_h), _col(.98, .97, .95, alpha), rounding)
        picture = (left + border, top + border)
        if polaroid.texture:
            dl.add_image_rounded(polaroid.texture, picture, (picture[0] + pw, picture[1] + ph), (0., 1.), (1., 0.),
                                 _col(1., 1., 1., alpha), rounding * .5)
        else:
            dl.add_rect_filled(picture, (picture[0] + pw, picture[1] + ph), _col(.16, .17, .2, alpha), rounding * .5)
        size = 15 * unit * scale_value
        if size >= 6 * unit:
            text_y = top + border + ph + (strip - size) * .5
            room = pw - self._text_width(polaroid.clock, size) - 12 * unit * scale_value
            caption = self._fit_text(polaroid.caption, size, room)
            self._text(dl, caption, size, (left + border, text_y), _col(.12, .12, .14, alpha))
            self._text(dl, polaroid.clock, size, (left + border + pw - self._text_width(polaroid.clock, size), text_y),
                       _col(.35, .35, .4, alpha))
        return True

    # Controls ------------------------------------------------------------------------------------------------
    def _publish(self, owner: str) -> None:
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            overlays.register_current_window(level=OverlayLevel.FLOATING, owner=owner)

    def _bar_window(self, ident: str, text: str, buttons: list[EndAction], center: tuple[float, float],
                    unit: float) -> None:
        """A bar of buttons under the top bar (the end of the run), with an optional note before them."""
        widths = [scene_button_width(action.label, unit=unit, label_size=CAPTION.px) for action in buttons]
        row = 46 * unit
        text_width = scene_label_width(text, unit=unit, size=CAPTION.px) if text else 0.
        w = (16 * unit + text_width + (12 * unit if text else 0.) + sum(widths) + 8 * unit * len(widths)
             + 6 * unit)
        x, y = center[0] - w * .5, center[1] - row * .5
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, w), row), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin(ident, False, _FLAGS):
                self._publish("scene:camera-director")
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + w, y + row), theme=get_theme(), unit=unit, rounding=12 * unit)
                cursor = x + 16 * unit
                if text:
                    scene_label(dl, (cursor, y), (cursor + text_width + 2 * unit, y + row), text, unit=unit,
                                size=CAPTION.px)
                    cursor += text_width + 12 * unit
                for action, button_width in zip(buttons, widths):
                    imgui.set_cursor_screen_pos((cursor, y + 6 * unit))
                    if scene_button(f"{ident}:{action.key}", action.label, size=(button_width, row - 12 * unit),
                                    unit=unit, kind="tile", label_size=CAPTION.px, enabled=action.enabled,
                                    primary=action is buttons[0]):
                        action.run()
                    if action.tooltip and imgui.is_item_hovered():
                        request_item_tooltip(action.tooltip)
                    self.control_rects[action.key] = (tuple(imgui.get_item_rect_min()),
                                                      tuple(imgui.get_item_rect_max()))
                    cursor += button_width + 8 * unit
            imgui.end()
        finally:
            imgui.pop_style_var()

    def _ceremony_has_buttons(self) -> bool:
        ceremony = self.app.__dict__.get("ceremony")
        return ceremony is not None and ceremony.shows_end_buttons

    def _draw_end(self, camera, unit: float, safe, band: float, snapshot: dict) -> None:
        actions = [EndAction("home", _T("Back to my view", DIRECTOR_TCTX), camera.back_to_my_view,
                             _T("Return to the view from before the run", DIRECTOR_TCTX))]
        for provider in tuple(self.end_actions):
            try:
                actions.extend(provider())
            except Exception:  # noqa: BLE001 - an extra button never hides the way back
                continue
        # Where the takeover note sits: under the top bar, clear of the composer and the avatar at the bottom.
        top = safe.y_min + band + 34 * unit
        self._bar_window("##CameraDirectorEnd", "", actions, ((safe.x_min + safe.x_max) * .5, top), unit)
        snapshot["end"] = [action.key for action in actions]


__all__ = ["DirectorOverlay", "EndAction", "SHOT_WORDS"]
