"""大师运镜 camera styles on screen: hero panels, the follow chips, the map's hero dots and the minimap.

While the director runs (``app.camera_director.directing``), the camera style ``director_heroes`` picks the look;
the styles with panels and tags need two heroes or more at once (``DIRECTOR.lanes``):

* ``LIVE`` (导播轮切): no panels; the director cuts between heroes (``DIRECTOR.set_live``); the director's slate names
  the hero on air.
* ``FOLLOW`` (跟拍): the camera stays on one hero (``DIRECTOR.set_follow``); a row of hero chips picks who.
* ``COMIC`` (漫画多宫格): up to six slanted panels over the stage, one per hero, each with its own camera on what
  that hero does; the acting hero's panel grows. More heroes switch live.
* ``PIP`` (主镜+小窗): the main view keeps the director's shot; the other heroes sit in small insets on the right.
* ``INSET`` (单小窗): the main view switches live; one inset shows the hero acting now.
* ``MAP``, ``ORBIT``, ``POV``: the main view's own moves (``gui/camera_director``), also for one hero; the map draws
  each hero as a dot where it works.

The corner minimap (``director_minimap``) draws boxes of what is made and coming, the heroes and the camera from
above, without rendering the scene. A ``FrameGuard`` steps COMIC and PIP down to INSET, and INSET to LIVE, while the
viewport stays under 30 frames a second; the next run starts from the chosen style again.

``tick`` runs on the Studio's modal TIMER: it reads the lanes, where they work and what is made, and renders at most
one panel per tick (about ``FPS`` frames a second per panel, round-robin), nothing while no panel shows. ``draw`` only
composites the last pictures and marks in ImGui, behind the Studio's windows; it never renders, moves the view or
touches Blender data.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, sin
import threading
from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.visibility.director import DIRECTOR, Lane, Signals, Subject, collect
from ..gui import effects_policy
from ..gui.app.themes import Theme, get_theme
from ..gui.camera_director import bounds_of, heading, letterbox_height, slate_band, subject_points
from ..gui.hero_view_render import PanelCamera, PanelTarget, keep_video_stills, panel_look, read_main_view
from ..gui.hero_views_layout import (RENDERED, STYLE_CHOICES, FrameGuard, Panel, Quad, Rect, acting_index,
                                     blend_quad, comic_layout, heroes_mode, inset_lane, map_fit, pip_layout, quad_uv,
                                     shrink_quad)
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_focus import _safe_area, _view
from ..gui.window_bounds import get_scene_content_rect
from .demo_player import hero_color
from .director_overlay import SHOT_WORDS
from ...i18n import _T
from ...i18n.translations.camera_director import CONTEXT as DIRECTOR_TCTX
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    from bpy.types import Context

    from ..gui.camera_director import CameraDirector
    from ..panels.app import AIStudio

# Frames a second each panel renders at most, by style; one panel renders per TIMER tick.
FPS = {"COMIC": 11., "PIP": 8., "INSET": 8.}
# Seconds: panels fade in and out; layout changes follow at this rate per second.
FADE = .3
MOVE = 7.
# The shutter flash on a panel whose hero takes a screenshot.
FLASH = .35
# Longest edge of a panel picture, in pixels (comic panels, insets).
MAX_EDGE = 720
INSET_EDGE = 480
# Text sizes (design px times the header unit); never below 16, they read over a moving scene.
TAG_PX = 18.
STATE_PX = 17.
# A failed render waits this long before the panel tries again.
RETRY = 2.
# Where heroes work and what is made are read this often (seconds).
SPOTS_EVERY = .25
BOXES_EVERY = .5
MAX_BOXES = 48
# The map's hero dots and the minimap (UI units): dot radius, the minimap's width range and share of the stage, its
# hero dots; the follow chips' row height.
DOT_RADIUS = 16.
MINIMAP_WIDTH = (220., 300.)
MINIMAP_SHARE = .2
MINIMAP_DOT = 7.
FOLLOW_ROW = 40.
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)


def _col(r: float, g: float, b: float, a: float) -> int:
    return imgui.get_color_u32((r, g, b, max(0., min(1., a))))


def _faded(color: tuple, alpha: float) -> int:
    return _col(color[0], color[1], color[2], color[3] * alpha if len(color) > 3 else alpha)


@dataclass
class _Slot:
    """A hero's panel: its camera, its picture, where it is drawn and how visible it is."""

    camera: PanelCamera
    target: PanelTarget
    lane: Lane
    order: int
    goal: Quad | None = None
    shown: Quad | None = None
    alpha: float = 0.
    present: bool = True
    rendered_at: float = 0.
    failed_until: float = 0.
    edge: int = MAX_EDGE


class HeroViews:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._closed = False
        self._slots: dict[str, _Slot] = {}
        self._lanes: tuple[Lane, ...] = ()
        self._mode = ""
        self._main = ""
        self._alpha = 0.
        # The dark stage behind comic panels (kept while they fade out).
        self._backdrop = False
        self._clock = monotonic()
        self._ticked = monotonic()
        self._orders: dict[str, int] = {}
        # The inset's hero (单小窗), the frame rate guard and the step it took for the next tick to announce.
        self._inset = ""
        self.guard = FrameGuard()
        self._stepped = ""
        self._was_directing = False
        # Where each hero works (world: the top centre of what it works on) and the dots drawn there (screen); what
        # is made and coming as ground boxes ((x1, y1, x2, y2), coming) for the minimap; when they were read.
        self._spots: dict[str, tuple[float, float, float]] = {}
        self._spots_at = -10.
        self._dots: dict[str, tuple[float, float]] = {}
        self._boxes: tuple[tuple[Rect, bool], ...] = ()
        self._boxes_at = -10.
        self._minimap = False
        self._theme: Theme | None = None
        self._accent_color: tuple = (1., 1., 1., 1.)
        self.control_rects: dict[str, tuple] = {}
        self.debug_snapshot: dict = {}

    # State ---------------------------------------------------------------------------------------------------
    @property
    def mode(self) -> str:
        """The camera style shown now (one of ``hero_views_layout.MODES``) or ""."""
        return self._mode

    @property
    def panels_shown(self) -> bool:
        return self._mode in RENDERED or self._alpha > 0.

    @property
    def covers_view(self) -> bool:
        """Comic panels hide the main view: marks placed on it would point at the wrong picture."""
        return self._backdrop and self._alpha >= .5

    @staticmethod
    def preference() -> str:
        try:
            return str(get_pref().director_heroes)
        except Exception:  # noqa: BLE001 - no add-on preferences (tests, unregistered)
            return "LIVE"

    @staticmethod
    def minimap_preference() -> bool:
        try:
            return bool(get_pref().director_minimap)
        except Exception:  # noqa: BLE001 - no add-on preferences (tests, unregistered)
            return False

    @staticmethod
    def follow(key: str) -> None:
        """Follow this hero (a lane key: its actor id) in the follow style; a hero's portrait or chip calls it."""
        DIRECTOR.follow(key)

    def _camera(self) -> CameraDirector | None:
        return self.app.__dict__.get("camera_director") if self.app is not None else None

    # Tick (modal TIMER) --------------------------------------------------------------------------------------
    def tick(self, context: Context) -> None:
        if self._closed or threading.current_thread() is not threading.main_thread():
            return
        camera = self._camera()
        directing = camera is not None and camera.directing
        if directing and not self._was_directing:
            # A new run starts from the chosen style again.
            self.guard.reset()
        self._was_directing = directing
        if self._stepped:
            name = next((label for key, label, _tip, _cost in STYLE_CHOICES if key == self._stepped), self._stepped)
            self._stepped = ""
            self.app.push_info_message(_T("Low frame rate: {style} for this run", DIRECTOR_TCTX).format(
                style=_T(name)))
        signals = collect() if directing else None
        lanes = DIRECTOR.lanes(signals) if signals is not None else ()
        mode = self.guard.apply(heroes_mode(self.preference(), len(lanes))) if directing else ""
        DIRECTOR.set_live(mode in {"LIVE", "INSET", "POV"})
        DIRECTOR.set_follow(mode == "FOLLOW")
        if mode in RENDERED and (camera.taken_over or (camera.shot is not None and camera.shot.final)):
            # The user holds the camera, or the run's closing shot plays: the real view shows.
            mode = ""
        self._lanes, self._mode = tuple(lanes), mode
        self._main = self._main_lane(camera, lanes) if mode in {"PIP", "INSET"} else ""
        if mode == "INSET":
            self._inset = inset_lane([lane.key for lane in lanes], [lane.kind for lane in lanes],
                                     [lane.since for lane in lanes], self._main, self._inset)
        now = monotonic()
        dt, self._ticked = min(.5, max(0., now - self._ticked)), now
        self._minimap = directing and self.minimap_preference()
        if signals is not None and (mode == "MAP" or self._minimap):
            self._read_places(signals, lanes, now)
        orders = self._orders
        for lane in lanes:
            orders.setdefault(lane.key, len(orders))
        if mode in {"COMIC", "PIP"}:
            live = {lane.key: lane for lane in lanes if lane.key != self._main}
        elif mode == "INSET":
            live = {lane.key: lane for lane in lanes if lane.key == self._inset}
        else:
            live = {}
        for key, lane in live.items():
            slot = self._slots.get(key)
            if slot is None:
                slot = self._slots[key] = _Slot(PanelCamera(orders[key]), PanelTarget(), lane, orders[key])
            slot.lane, slot.present = lane, True
        for key, slot in list(self._slots.items()):
            if key not in live:
                slot.present = False
            if not slot.present and slot.alpha <= 0.:
                slot.target.free()
                del self._slots[key]
        if not self._slots:
            if not lanes:
                self._orders.clear()
            return
        try:
            if context.space_data is None or context.space_data.type != "VIEW_3D":
                return
        except (AttributeError, ReferenceError):
            return
        self._render_next(context, now, dt)

    @staticmethod
    def _main_lane(camera: CameraDirector, lanes: tuple[Lane, ...]) -> str:
        """The hero the main view shows in PIP: the one the director's shot follows, else the acting one."""
        shot = camera.shot
        if shot is not None and shot.actor:
            for lane in lanes:
                if lane.actor == shot.actor:
                    return lane.key
        index = acting_index([lane.kind for lane in lanes], [lane.since for lane in lanes])
        return lanes[index if index >= 0 else 0].key if lanes else ""

    def _render_next(self, context: Context, now: float, dt: float) -> None:
        """Render the panel that waited longest, if its frame is due."""
        rate = FPS.get(self._mode, 8.)
        due = [slot for slot in self._slots.values() if slot.present and slot.goal is not None
               and now - slot.rendered_at >= 1. / rate and now >= slot.failed_until]
        if not due:
            return
        slot = min(due, key=lambda item: item.rendered_at)
        try:
            region = context.region
            scale = float(region.width) / max(1., float(self.app.screen_width))
            x1, y1, x2, y2 = Panel(0, slot.goal).rect
            width, height = max(16., (x2 - x1) * scale), max(16., (y2 - y1) * scale)
            fit = min(1., slot.edge / max(width, height))
            # Round to 16 px so a growing panel does not reallocate its picture every frame.
            size = (max(16, int(width * fit) // 16 * 16), max(16, int(height * fit) // 16 * 16))
            step = dt if slot.rendered_at <= 0. else min(.5, now - slot.rendered_at)
            slot.camera.step(slot.lane.subject, slot.lane.kind, size, read_main_view(context), step,
                             reduced=effects_policy.reduced_motion())
            slot.target.render(context, size, slot.camera, panel_look(context.space_data))
            slot.rendered_at = now
        except Exception:  # noqa: BLE001 - one panel's failure never stops the others or the TIMER
            slot.failed_until = now + RETRY
            slot.rendered_at = now
            logger.exception("Hero panel render failed")

    def _read_places(self, signals: Signals, lanes: tuple[Lane, ...], now: float) -> None:
        """Where each hero works (the map's dots) and the ground boxes of what is made and coming (the minimap)."""
        if now - self._spots_at >= SPOTS_EVERY:
            self._spots_at = now
            keys = set()
            for lane in lanes:
                keys.add(lane.key)
                bounds = bounds_of(subject_points(lane.subject)) if not lane.subject.empty else None
                if bounds is not None:
                    (x1, y1, _z1), (x2, y2, z2) = bounds
                    self._spots[lane.key] = ((x1 + x2) * .5, (y1 + y2) * .5, z2)
            for key in [key for key in self._spots if key not in keys]:
                del self._spots[key]
        if self._minimap and now - self._boxes_at >= BOXES_EVERY:
            self._boxes_at = now
            boxes: list[tuple[Rect, bool]] = []
            for name in DIRECTOR.made()[-MAX_BOXES:]:
                bounds = bounds_of(subject_points(Subject(objects=(name,))))
                if bounds is not None:
                    boxes.append(((bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]), False))
            for wait in signals.waits[:MAX_BOXES]:
                bounds = bounds_of(subject_points(Subject(point=wait.point, size=wait.size, dims=wait.dims)))
                if bounds is not None:
                    boxes.append(((bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1]), True))
            self._boxes = tuple(boxes)

    # Drawing (ImGui) -----------------------------------------------------------------------------------------
    def draw(self) -> None:
        if self._closed:
            return
        camera = self._camera()
        if camera is None:
            return
        now = monotonic()
        dt, self._clock = min(.25, max(0., now - self._clock)), now
        reduced = effects_policy.reduced_motion()
        app = self.app
        unit = header_unit(app.screen_scale)
        mode = self._mode
        panels = mode in RENDERED
        stepped = self.guard.frame(now, mode if panels else "")
        if stepped:
            self._stepped = stepped
        target = 1. if panels else 0.
        if reduced:
            self._alpha = target
        elif target > self._alpha:
            self._alpha = min(target, self._alpha + dt / FADE)
        else:
            self._alpha = max(target, self._alpha - dt / FADE)
        snapshot: dict = {"mode": mode, "lanes": len(self._lanes), "alpha": round(self._alpha, 3),
                          "cap": self.guard.cap, "fps": round(self.guard.rate, 1)}
        self.control_rects = {}
        dl = imgui.get_background_draw_list()
        if not self._slots and self._alpha <= 0.:
            self._draw_marks(dl, camera, unit, dt, reduced, snapshot)
            self.debug_snapshot = snapshot
            return
        stage = self._stage(camera)
        if panels:
            self._place(stage, unit)
        follow = 1. if reduced else 1. - exp(-dt * MOVE)
        fade = 1. if reduced else dt / FADE
        if panels:
            self._backdrop = mode == "COMIC"
        if self._backdrop and self._alpha > 0.:
            x1, y1, x2, y2 = stage
            dl.add_rect_filled((x1, y1), (x2, y2), _col(.03, .03, .04, .94 * self._alpha))
        drawn = []
        for key, slot in sorted(self._slots.items(), key=lambda item: item[1].order):
            want = 1. if slot.present and panels else 0.
            slot.alpha = want if reduced else (min(want, slot.alpha + fade) if want > slot.alpha
                                               else max(want, slot.alpha - fade))
            if slot.goal is None:
                continue
            if slot.shown is None:
                slot.shown = slot.goal if reduced else shrink_quad(slot.goal, .9)
            slot.shown = blend_quad(slot.shown, slot.goal, follow)
            if slot.alpha <= 0.:
                continue
            self._draw_panel(dl, slot, now, unit)
            drawn.append(key)
        if drawn:
            keep_video_stills()
        if mode == "PIP":
            self._draw_main_tag(dl, stage, unit)
        self._draw_marks(dl, camera, unit, dt, reduced, snapshot)
        snapshot["panels"] = {key: [tuple(round(v, 1) for v in point) for point in self._slots[key].shown]
                              for key in drawn}
        self.debug_snapshot = snapshot
        if panels or self._alpha > 0.:
            app._tag_host_redraw()

    def _draw_marks(self, dl: imgui.DrawList, camera: CameraDirector, unit: float, dt: float, reduced: bool,
                    snapshot: dict) -> None:
        """Over the panels: the follow chips, the map's hero dots and the minimap."""
        mode = self._mode
        # Live switching draws no tag of its own: the director's slate already names the hero and what it does
        # (a red 直播中 tag beside it read as a real broadcast).
        snapshot["on_air"] = DIRECTOR.on_air if mode in {"LIVE", "INSET", "POV"} else ""
        if mode == "FOLLOW":
            self._draw_follow(camera, unit, snapshot)
        if mode == "MAP":
            self._draw_dots(dl, unit, dt, reduced, snapshot)
        else:
            self._dots.clear()
        if self._minimap and camera.directing:
            self._draw_minimap(dl, camera, unit, snapshot)

    def _stage(self, camera: CameraDirector) -> Rect:
        """The scene area the panels may cover (ImGui units): the free part of the 3D view the overlay frames,
        inside the letterbox bars, or under the slate, in cinematic shots."""
        app = self.app
        width, height = float(app.screen_width), float(app.screen_height)
        try:
            region = app.context.region
            x1, y1, x2, y2 = _safe_area(app, app.context)
            sx, sy = width / max(1., float(region.width)), height / max(1., float(region.height))
            x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            safe = get_scene_content_rect(app)
            x1, y1, x2, y2 = safe.x_min, safe.y_min, safe.x_max, safe.y_max
        if camera.intensity == "CINEMATIC":
            unit, height = header_unit(app.screen_scale), y2 - y1
            if camera.letterbox:
                y2 -= letterbox_height(height, unit)
            y1 += slate_band(camera.frame, height, unit)
        return x1, y1, x2, max(y1 + 1., y2)

    def _place(self, stage: Rect, unit: float) -> None:
        """Set each shown slot's goal quad for the current mode and lanes."""
        shown = [lane for lane in self._lanes if lane.key in self._slots and self._slots[lane.key].present]
        if self._mode == "COMIC":
            acting = acting_index([lane.kind for lane in shown], [lane.since for lane in shown])
            layout = comic_layout(stage, len(shown), acting, gutter=14. * unit)
            edge = MAX_EDGE
        elif self._mode == "INSET":
            layout = pip_layout(stage, min(1, len(shown)), unit=unit, gutter=14. * unit)
            edge = INSET_EDGE
        else:
            layout = pip_layout(stage, len(shown), unit=unit, gutter=14. * unit)
            edge = INSET_EDGE
        for lane, panel in zip(shown, layout):
            slot = self._slots[lane.key]
            slot.goal, slot.edge = panel.quad, edge
        for lane in shown[len(layout):]:
            # No room left (a very short stage): the slot fades out.
            self._slots[lane.key].present = False

    # Pieces --------------------------------------------------------------------------------------------------
    def _font(self) -> imgui.Font:
        return self.app.font_manager.bold_font

    def _text_width(self, text: str, size: float) -> float:
        imgui.push_font(self._font(), size)
        try:
            return imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()

    def _fit(self, text: str, size: float, room: float) -> str:
        while len(text) > 2 and self._text_width(text, size) > room:
            text = text[:-2] + "…" if not text.endswith("…") else text[:-3] + "…"
        return text

    def _name(self, lane: Lane, order: int) -> str:
        return lane.name or _T("Hero {number}", DIRECTOR_TCTX).format(number=order + 1)

    @staticmethod
    def _color(lane: Lane, order: int) -> tuple:
        return tuple(hero_color(lane.slot if lane.slot > 0 else order + 1))

    def _draw_panel(self, dl: imgui.DrawList, slot: _Slot, now: float, unit: float) -> None:
        quad, alpha, lane = slot.shown, slot.alpha, slot.lane
        x1, y1, x2, y2 = Panel(0, quad).rect
        color = self._color(lane, slot.order)
        texture = slot.target.texture_id
        if texture and slot.target.frames:
            dl.add_image_quad(texture, *quad, *quad_uv(quad, (x1, y1, x2, y2)), _col(1., 1., 1., alpha))
        else:
            dl.add_quad_filled(*quad, _col(.11, .115, .13, alpha))
        if lane.kind == "shot" and 0. <= now - lane.since < FLASH and not effects_policy.reduced_motion():
            dl.add_quad_filled(*quad, _col(1., 1., 1., .6 * (1. - (now - lane.since) / FLASH) * alpha))
        acting = lane.kind in {"act", "shot"}
        if lane.kind == "wait" and lane.subject.point is not None and slot.target.frames:
            self._draw_brackets(dl, slot, (x1, y1, x2, y2), color, alpha, unit)
        # Ink: the acting hero's panel in its color, the others in a light line.
        if acting:
            dl.add_quad(*quad, _faded(color, .95 * alpha), 4. * unit)
        else:
            dl.add_quad(*quad, _col(.92, .92, .95, .5 * alpha), 2. * unit)
        self._draw_tag(dl, quad, lane, slot.order, color, alpha, unit)

    def _draw_tag(self, dl: imgui.DrawList, quad: Quad, lane: Lane, order: int, color: tuple, alpha: float,
                  unit: float) -> None:
        """The hero's name on a chip of its color and its one-word state, at the panel's top-left corner."""
        (lx, ly), (rx, _ry) = quad[0], quad[1]
        room = max(0., rx - lx - 36. * unit)
        size, state_size = TAG_PX * unit, STATE_PX * unit
        word = _T(SHOT_WORDS.get(lane.kind, "Think"), DIRECTOR_TCTX)
        word_width = self._text_width(word, state_size)
        name = self._fit(self._name(lane, order), size, max(40. * unit, room - word_width - 40. * unit))
        name_width = self._text_width(name, size)
        pad, lean = 10. * unit, 6. * unit
        h = size + 12. * unit
        x, y = lx + 12. * unit, ly + 10. * unit
        w = name_width + pad * 2
        dl.add_quad_filled((x + lean, y), (x + w + lean, y), (x + w - lean, y + h), (x - lean, y + h),
                           _faded(color, .96 * alpha))
        dl.add_text(self._font(), size, (x + pad, y + (h - size) * .5), _col(.06, .06, .08, alpha), name)
        sx = x + w + 6. * unit
        sw = word_width + pad * 2
        if sx + sw <= rx - 8. * unit:
            dl.add_quad_filled((sx + lean, y), (sx + sw + lean, y), (sx + sw - lean, y + h), (sx - lean, y + h),
                               _col(.04, .04, .05, .82 * alpha))
            dl.add_text(self._font(), state_size, (sx + pad, y + (h - state_size) * .5),
                        _col(1., .82, .2, alpha) if lane.kind in {"act", "shot"} else _col(1., 1., 1., .9 * alpha),
                        word)

    def _draw_brackets(self, dl: imgui.DrawList, slot: _Slot, rect: Rect, color: tuple, alpha: float,
                       unit: float) -> None:
        """Corner brackets around what a waiting hero is making (its placeholder is not in the picture)."""
        width, height = slot.target.size
        x1, y1, x2, y2 = rect
        points = []
        for point in subject_points(slot.lane.subject):
            projected = slot.camera.project(point, (width, height))
            if projected is None:
                return
            points.append((x1 + projected[0] / max(1, width) * (x2 - x1),
                           y1 + projected[1] / max(1, height) * (y2 - y1)))
        if not points:
            return
        lo = (max(x1, min(p[0] for p in points)), max(y1, min(p[1] for p in points)))
        hi = (min(x2, max(p[0] for p in points)), min(y2, max(p[1] for p in points)))
        if hi[0] - lo[0] < 4 or hi[1] - lo[1] < 4:
            return
        leg = min(22. * unit, (hi[0] - lo[0]) * .3, (hi[1] - lo[1]) * .3)
        ink = _faded(color, .9 * alpha)
        thick = 3. * unit
        for cx, sx in ((lo[0], 1.), (hi[0], -1.)):
            for cy, sy in ((lo[1], 1.), (hi[1], -1.)):
                dl.add_line((cx, cy), (cx + sx * leg, cy), ink, thick)
                dl.add_line((cx, cy), (cx, cy + sy * leg), ink, thick)

    def _draw_main_tag(self, dl: imgui.DrawList, stage: Rect, unit: float) -> None:
        """PIP: the main view's hero, top-left of the stage."""
        lane = next((lane for lane in self._lanes if lane.key == self._main), None)
        if lane is None:
            return
        order = self._orders.get(lane.key, 0)
        corner = (stage[0] + 14. * unit, stage[1] + 8. * unit)
        right = stage[0] + (stage[2] - stage[0]) * .6
        quad = (corner, (right, corner[1]), (right, corner[1] + 40. * unit), (corner[0], corner[1] + 40. * unit))
        self._draw_tag(dl, quad, lane, order, self._color(lane, order), self._alpha, unit)

    def _draw_follow(self, camera: CameraDirector, unit: float, snapshot: dict) -> None:
        """FOLLOW: "Follow" and a chip per hero at the stage's top-right; the followed hero's chip in its color, a
        click follows another."""
        lanes = self._lanes
        followed = DIRECTOR.followed
        snapshot["followed"] = followed
        if not lanes:
            return
        stage = self._stage(camera)
        size = TAG_PX * unit
        pad, gap, row = 12. * unit, 8. * unit, FOLLOW_ROW * unit
        label = _T("Follow", DIRECTOR_TCTX)
        names = [self._fit(self._name(lane, self._orders.get(lane.key, 0)), size, 180. * unit) for lane in lanes]
        widths = [self._text_width(name, size) + pad * 2 for name in names]
        label_width = self._text_width(label, size)
        width = label_width + pad * 2 + sum(widths) + gap * len(widths)
        x, y = max(stage[0], stage[2] - 16. * unit - width), stage[1] + 12. * unit
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1., width), row), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##CameraDirectorFollow", False, _FLAGS):
                overlays = self.app.__dict__.get("overlay_manager")
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.FLOATING, owner="scene:camera-director")
                dl = imgui.get_window_draw_list()
                dl.add_rect_filled((x, y), (x + width, y + row), _col(.02, .02, .03, .62), row * .5)
                dl.add_text(self._font(), size, (x + pad, y + (row - size) * .5), _col(1., 1., 1., .8), label)
                cursor = x + pad * 2 + label_width
                for lane, name, chip in zip(lanes, names, widths):
                    order = self._orders.get(lane.key, 0)
                    imgui.set_cursor_screen_pos((cursor, y + 4. * unit))
                    if imgui.invisible_button(f"##follow:{lane.key}", (chip, row - 8. * unit)):
                        DIRECTOR.follow(lane.key)
                    hovered = imgui.is_item_hovered()
                    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                    self.control_rects["follow:" + lane.key] = (lo, hi)
                    color = self._color(lane, order)
                    chosen = lane.key == followed
                    if chosen:
                        dl.add_rect_filled(lo, hi, _faded(color, .96), (hi[1] - lo[1]) * .5)
                    else:
                        dl.add_rect(lo, hi, _faded(color, .95 if hovered else .7), (hi[1] - lo[1]) * .5,
                                    thickness=2. * unit)
                    ink = _col(.06, .06, .08, 1.) if chosen else _col(1., 1., 1., .95)
                    dl.add_text(self._font(), size, (lo[0] + pad, lo[1] + (hi[1] - lo[1] - size) * .5), ink, name)
                    cursor += chip + gap
            imgui.end()
        finally:
            imgui.pop_style_var()

    def _project(self, point: tuple[float, float, float]) -> tuple[float, float] | None:
        """A world point on the Studio's screen (ImGui units), None behind the view."""
        app = self.app
        context = app.context
        region = context.region
        matrix = _view(context).perspective_matrix
        x, y, z = point
        clip = [matrix[row][0] * x + matrix[row][1] * y + matrix[row][2] * z + matrix[row][3] for row in range(4)]
        if clip[3] <= 1e-6:
            return None
        width, height = float(app.screen_width), float(app.screen_height)
        sx, sy = width / max(1., float(region.width)), height / max(1., float(region.height))
        return ((clip[0] / clip[3] * .5 + .5) * region.width * sx, (.5 - clip[1] / clip[3] * .5) * region.height * sy)

    def _draw_dots(self, dl: imgui.DrawList, unit: float, dt: float, reduced: bool, snapshot: dict) -> None:
        """MAP: each hero as a dot of its color with its initial where it works; the acting hero's dot rings."""
        follow = 1. if reduced else 1. - exp(-dt * MOVE)
        size, radius = TAG_PX * unit, DOT_RADIUS * unit
        drawn = {}
        for lane in self._lanes:
            spot = self._spots.get(lane.key)
            if spot is None:
                continue
            try:
                point = self._project(spot)
            except (AttributeError, ReferenceError, RuntimeError, IndexError):
                return
            if point is None:
                continue
            last = self._dots.get(lane.key)
            if last is not None:
                point = (last[0] + (point[0] - last[0]) * follow, last[1] + (point[1] - last[1]) * follow)
            self._dots[lane.key] = point
            order = self._orders.get(lane.key, 0)
            color = self._color(lane, order)
            centre = (point[0], point[1] - radius - 6. * unit)
            dl.add_line(centre, point, _faded(color, .8), 2. * unit)
            if lane.kind in {"act", "shot"}:
                pulse = 0. if reduced else (monotonic() * 1.4) % 1.
                dl.add_circle(centre, radius * (1.2 + .5 * pulse), _faded(color, .7 * (1. - pulse)), 0, 3. * unit)
            dl.add_circle_filled(centre, radius, _faded(color, .97))
            dl.add_circle(centre, radius, _col(1., 1., 1., .9), 0, 2. * unit)
            initial = self._name(lane, order)[:1].upper()
            dl.add_text(self._font(), size, (centre[0] - self._text_width(initial, size) * .5, centre[1] - size * .5),
                        _col(.06, .06, .08, 1.), initial)
            drawn[lane.key] = tuple(round(v, 1) for v in centre)
        for key in [key for key in self._dots if key not in drawn]:
            del self._dots[key]
        snapshot["dots"] = drawn

    def _draw_minimap(self, dl: imgui.DrawList, camera: CameraDirector, unit: float, snapshot: dict) -> None:
        """A small top-down map at the stage's bottom-right: what is made (white), what is coming (accent
        boxes), the heroes as dots and the camera as a wedge; nothing of the scene is rendered."""
        stage = self._stage(camera)
        width = max(MINIMAP_WIDTH[0] * unit, min(MINIMAP_WIDTH[1] * unit, (stage[2] - stage[0]) * MINIMAP_SHARE))
        height = width * .72
        x2, y2 = stage[2] - 16. * unit, stage[3] - 18. * unit
        x1, y1 = x2 - width, y2 - height
        if x1 < stage[0] or y1 < stage[1]:
            return
        rects = [box for box, _coming in self._boxes]
        spots = [self._spots[lane.key] for lane in self._lanes if lane.key in self._spots]
        try:
            view = _view(self.app.context)
            location, distance = tuple(view.view_location), float(view.view_distance)
            yaw = heading(tuple(view.view_rotation))
        except (AttributeError, ReferenceError, RuntimeError):
            return
        xs = [x for rect in rects for x in (rect[0], rect[2])] + [spot[0] for spot in spots]
        ys = [y for rect in rects for y in (rect[1], rect[3])] + [spot[1] for spot in spots]
        if not xs:
            xs, ys = [location[0] - distance * .5, location[0] + distance * .5], [location[1] - distance * .5,
                                                                                  location[1] + distance * .5]
        span = max(max(xs) - min(xs), max(ys) - min(ys), .5) * .12
        bounds = (min(xs) - span, min(ys) - span, max(xs) + span, max(ys) + span)
        dl.add_rect_filled((x1, y1), (x2, y2), _col(.03, .03, .04, .72), 10. * unit)
        dl.add_rect((x1, y1), (x2, y2), _col(1., 1., 1., .22), 10. * unit, thickness=1.5 * unit)
        s, ox, oy = map_fit(bounds, (x1, y1, x2, y2), 12. * unit)

        def at(x: float, y: float) -> tuple[float, float]:
            return ox + x * s, oy - y * s

        accent = tuple(self._accent())
        for (bx1, by1, bx2, by2), coming in self._boxes:
            lo, hi = at(bx1, by2), at(bx2, by1)
            if coming:
                dl.add_rect_filled(lo, hi, _faded(accent, .18))
                dl.add_rect(lo, hi, _faded(accent, .9), 0., thickness=1.5 * unit)
            else:
                dl.add_rect_filled(lo, hi, _col(1., 1., 1., .14))
                dl.add_rect(lo, hi, _col(1., 1., 1., .8), 0., thickness=1.5 * unit)
        # The camera: a wedge from where the eye stands, pointing where it looks (kept inside the map).
        forward = (-sin(yaw), cos(yaw))
        eye = at(location[0] - forward[0] * distance * .35, location[1] - forward[1] * distance * .35)
        eye = (min(x2 - 8. * unit, max(x1 + 8. * unit, eye[0])), min(y2 - 8. * unit, max(y1 + 8. * unit, eye[1])))
        ahead = (forward[0], -forward[1])
        side = (-ahead[1], ahead[0])
        tip = (eye[0] + ahead[0] * 16. * unit, eye[1] + ahead[1] * 16. * unit)
        dl.add_triangle_filled((eye[0] + side[0] * 8. * unit, eye[1] + side[1] * 8. * unit),
                               (eye[0] - side[0] * 8. * unit, eye[1] - side[1] * 8. * unit), tip,
                               _col(1., 1., 1., .85))
        for lane in self._lanes:
            spot = self._spots.get(lane.key)
            if spot is None:
                continue
            color = self._color(lane, self._orders.get(lane.key, 0))
            point = at(spot[0], spot[1])
            dl.add_circle_filled(point, MINIMAP_DOT * unit, _faded(color, .98))
            dl.add_circle(point, MINIMAP_DOT * unit, _col(1., 1., 1., .9), 0, 1.5 * unit)
        snapshot["minimap"] = {"rect": (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                               "boxes": len(self._boxes), "heroes": len(spots)}

    def _accent(self) -> tuple:
        theme = get_theme()
        if theme is not self._theme:
            self._theme, self._accent_color = theme, tuple(theme.palette.accent)
        return self._accent_color

    # Lifetime ------------------------------------------------------------------------------------------------
    def free(self) -> None:
        """Drop every picture (the panels went away for good, or Blender is about to lose the GPU context)."""
        for slot in self._slots.values():
            slot.target.free()
        self._slots.clear()
        self._alpha = 0.

    def close(self) -> None:
        self.free()
        DIRECTOR.set_live(False)
        self._closed = True
        self._lanes = ()
        self.app = None


__all__ = ["HeroViews"]
