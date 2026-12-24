"""任务追踪: the live tracker card at the top right of the stage, just left of the Studio's tool column.

One card per running task (tabs on top when several conversations run at once): a progress ring ("4/7"), the task's
title, its phase word in gold and the time left, then one row per objective with a checkbox (pending, in progress
pulsing gold, done with a green tick and a strike, cancelled grey), its time once done, and who works on it below
(heroes with their portraits, generations with their percent). Every run starts folded into one line (ring, title,
phase word, time left); a click on the line or the chevron opens it and it stays open for the rest of that run, the
chevron or Esc over the card folds it again. Open, it takes at most ``MAX_SHARE`` of the stage and its rows scroll.
The header drags it (the place is kept for the conversation). A finished objective ticks, a short "目标完成" note
pops above the card and, unless switched off, a short sound plays.

进行中 3: while one task runs with nothing to warn about, the folded card is only a small ring with the percentage in
the corner; the pointer on it opens the phases until it leaves, a click keeps them open.

Objectives come from ``agent/visibility/quest.QUEST``. The level (``ceremony_demo`` / ``ceremony_agent``) decides:
Off shows no card; Simple and Full both start folded. A piece that is slow or not responding (``HEARTBEAT``) puts a
dot on the line and, folded or not, its note and answers under the card. The card folds itself while the camera
director plays its closing shot and hides while the finish page is open. A click on a row opens the chat at the task
list and selects what that objective's workers made. Only the card takes the mouse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.roles.localization import active_locale
from ..agent.speaker_identity import display_speaker_name
from ..agent.ui import task_style
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.ui.task_line import fraction
from ..agent.visibility.ceremony import clock_text, level_for
from ..agent.visibility.crew import CREW
from ..agent.visibility.demo import DEMO
from ..agent.visibility.heartbeat import (BUILD, GENERATION, HEARTBEAT, HERO, MODEL, SLOW, STALLED, LaneState,
                                          SKIP, WAIT)
from ..agent.visibility.quest import QUEST, Objective, QuestState, Worker
from ..agent.visibility.run_progress import PROGRESS
from ..agent.visibility.settlement import REASON_WORDS
from ..audio.sound_manager import SoundManager
from ..gui import effects_policy
from ..gui.app.themes import get_theme
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.run_progress_text import phase_word, progress_line
from ..gui.scene_focus import _safe_area
from ..gui.scene_surfaces import draw_framed_surface
from ..gui.tooltip import request_item_tooltip
from ..gui.typography import BODY, CAPTION, NOTE, SECTION_TITLE, STRONG_NOTE, font_px
from ..gui.window_bounds import get_scene_content_rect
from ..panels.types import AIStudioPanelType
from .demo_player import hero_color
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...i18n.translations.ceremony import CONTEXT as CEREMONY_TCTX
from ...i18n.translations.heartbeat import CONTEXT as HEARTBEAT_TCTX
from ...i18n.translations.quest import CONTEXT as QUEST_TCTX
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    import bpy

    from ..panels.app import AIStudio

_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_NAV)
_NOTE_FLAGS = _FLAGS | imgui.WindowFlags.NO_INPUTS
OWNER = "scene:quest"

# Colors (RGB).
GOLD = (1., .824, .247)
GREEN = (.35, .84, .5)
GREY = (.58, .59, .64)
WHITE = (1., 1., 1.)
RED = (1., .38, .38)
MUTED = (.74, .75, .8)
ACCENT = (.486, .361, 1.)
# Sizes in design px (times the header unit).
CARD_W = 400.
FOLDED_W = 320.
PAD = 14.
MARGIN = 16.
TAB_H = 34.
HEADER_H = 68.
FOLDED_H = 44.
ROW_H = 38.
WORKER_H = 32.
MORE_H = 28.
RING_R = 22.
BOX = 20.
AVATAR = 24.
# The heartbeat line at the card's foot (a piece that is slow or not responding) and its answers when stalled.
ALERT_H = 34.
ALERT_ACTIONS_H = 44.
BEAT_DOT = 4.5
# The one-line card's ring, of the open card's.
FOLDED_RING = .72
# Open, the card takes at most this share of the stage's height; its rows scroll inside.
MAX_SHARE = .44
# At most this many objective rows and workers per row; the rest are counted.
MAX_ROWS = 60
MAX_WORKERS = 4
# Seconds: the completion note, the tick, a new row sliding in, the flash, a finished card lingering.
NOTE_SECONDS = 1.2
TICK_SECONDS = .45
SLIDE_SECONDS = .3
FLASH_SECONDS = 1.2
FINISH_LINGER = 3.
# The corner ring (进行中 3): its height, ring radius and side padding; the phases stay open this long after the
# pointer leaves them.
CORNER_H = 40.
# The slate's ring counts as shown for this long after it was drawn (the two draw in either order).
SLATE_FRESH = .3
CORNER_R = 11.
CORNER_PAD = 12.
PEEK_SECONDS = .35
_CLOSING_SHOTS = frozenset({"reveal", "replay"})


# A line below the header: ("row", objective), ("worker", worker) or ("more", count), and its height.
_Line = tuple[str, Objective | Worker | int | None, float]


@dataclass
class _Track:
    """What the card remembers about one tracked run."""

    folded: bool
    level: str
    # The user opened the card during this run: it stays open until they fold it.
    opened: bool = False
    # Scroll the rows to the objective in progress on the next frame (just opened).
    scroll_to_current: bool = False
    seen: dict[str, str] = field(default_factory=dict)
    ticked: dict[str, float] = field(default_factory=dict)
    appeared: dict[str, float] = field(default_factory=dict)
    first: bool = True
    reveal_at: float = 0.
    linger_until: float = 0.


@dataclass(frozen=True)
class _Note:
    session_id: str
    text: str
    at: float


def _col(rgb: tuple[float, float, float], a: float = 1.) -> int:
    return imgui.get_color_u32((rgb[0], rgb[1], rgb[2], max(0., min(1., a))))


def _settlement_open(app: AIStudio) -> bool:
    """The finish page is open: the card steps aside."""
    ceremony = app.__dict__.get("ceremony")
    return ceremony is not None and ceremony.settlement_open


def stopped(state: QuestState) -> bool:
    """The run ended without finishing (interrupted, failed, paused)."""
    return not state.live and state.ended_status != "completed"


_KIND_WORDS = {MODEL: "Model reply", BUILD: "Background Blender", GENERATION: "Cloud generation", HERO: "Hero"}
_STATE_TONES = {SLOW: GOLD, STALLED: RED}


def alert_lane(lanes: tuple[LaneState, ...]) -> LaneState | None:
    """The lane the card's foot speaks about: the first not responding, else the first slow one."""
    return next((lane for lane in lanes if lane.state == STALLED),
                next((lane for lane in lanes if lane.state == SLOW), None))


def worst_by_actor(lanes: tuple[LaneState, ...]) -> dict[str, LaneState]:
    """Each hero's worst lane (lanes with no hero are left out)."""
    rank = {SLOW: 1, STALLED: 2}
    result: dict[str, LaneState] = {}
    for lane in lanes:
        if lane.actor and (lane.actor not in result
                           or rank.get(lane.state, 0) > rank.get(result[lane.actor].state, 0)):
            result[lane.actor] = lane
    return result


def lane_text(lane: LaneState) -> str:
    """What the card's foot says about a lane: "Hertz · 后台 Blender · 18 秒没动静"."""
    if lane.note:
        body = _T(lane.note, HEARTBEAT_TCTX).format(**lane.values)
    else:
        body = _T("Quiet for {seconds} s", HEARTBEAT_TCTX).format(seconds=int(lane.quiet))
    parts = [lane.name] if lane.name else []
    if lane.kind != HERO or not lane.name:
        parts.append(_T(_KIND_WORDS.get(lane.kind, "Model reply"), HEARTBEAT_TCTX))
    return " · ".join([*parts, body])


def objective_label(objective: Objective) -> str:
    """What a row says: the task list's text, or the phase word of an objective made from a phase."""
    return phase_word(objective.phase) if objective.from_phase else objective.text


def completions(seen: dict[str, str], objectives: tuple[Objective, ...]) -> tuple[Objective, ...]:
    """The objectives that became completed since ``seen`` (id → status) was noted."""
    return tuple(item for item in objectives if item.status == "completed" and seen.get(item.id) != "completed")


def row_window(objectives: tuple[Objective, ...], limit: int) -> tuple[int, int]:
    """(first, end) of the rows to show: all of them, or ``limit`` rows around the one in progress with the two done
    just before it."""
    count = len(objectives)
    if count <= limit:
        return 0, count
    current = next((index for index, item in enumerate(objectives) if item.status == "in_progress"),
                   next((index for index, item in enumerate(objectives) if item.status == "pending"), count - 1))
    first = max(0, min(current - 2, count - limit))
    return first, first + limit


def closing_shot(app: AIStudio) -> bool:
    """The camera director plays the run's closing or reveal shot: the card steps out of the way."""
    camera = app.__dict__.get("camera_director")
    shot = camera.shot if camera is not None else None
    return shot is not None and (shot.final or shot.kind in _CLOSING_SHOTS)


class QuestTracker:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._closed = False
        self._tracks: dict[str, _Track] = {}
        self._reveal_at: dict[str, float] = {}
        # Where the user dragged each conversation's card, from its default place (kept across its runs).
        self._offsets: dict[str, tuple[float, float]] = {}
        self._active = ""
        self._note: _Note | None = None
        self._flash: tuple[str, float] | None = None
        self._dragging = False
        # The card's rectangle (x, y, w, h, Studio coordinates) for the start banner to fly into; None: no card.
        self.anchor_rect: tuple[float, float, float, float] | None = None
        self.visible = False
        self.control_rects: dict[str, tuple] = {}
        self.debug_snapshot: dict = {}
        # The tracked run's lanes by hero (state id), for the hero rows' dots.
        self._beats: dict[str, LaneState] = {}
        # The pointer is over the card (last frame): Esc folds it then.
        self._hovered = False
        # The header was dragged since the button was pressed (a release then is not a click).
        self._moved = False
        # The rows' (scroll, most scroll) last frame, for the checks.
        self.debug_scroll = (0., 0.)
        # The corner ring opened under the pointer until then (monotonic seconds).
        self._peek_until = 0.
        # Set by a fold; the pointer has to leave before the ring opens under it again.
        self._peek_blocked = False

    @property
    def keyboard_owned(self) -> bool:
        """Esc folds the open card while the pointer is over it."""
        track = self._tracks.get(self._active)
        return self.visible and self._hovered and track is not None and not track.folded

    def escape(self) -> bool:
        """Fold the open card under the pointer (the host's Esc routing); True when it did."""
        if not self.keyboard_owned:
            return False
        self.fold(self._active)
        return True

    def fold(self, session_id: str) -> None:
        track = self._tracks.get(session_id)
        if track is not None:
            track.folded, track.opened = True, False
            # Folded under the pointer: the ring stays a ring until the pointer leaves it.
            self._peek_until, self._peek_blocked = 0., True
            self.app._tag_host_redraw()

    def unfold(self, session_id: str) -> None:
        track = self._tracks.get(session_id)
        if track is not None:
            track.folded, track.opened, track.scroll_to_current = False, True, True
            self.app._tag_host_redraw()

    def close(self) -> None:
        self._closed = True
        self._tracks.clear()
        self.visible = False
        self.anchor_rect = None

    # Others --------------------------------------------------------------------------------------------------------
    def tracks(self, session_id: str) -> bool:
        """The card follows this conversation's run (its level is not Off)."""
        return session_id in self._tracks

    def flash(self, session_id: str) -> None:
        """Bring the conversation's card to the front with a short pulse (the chat's "Tracking" line)."""
        if session_id in self._tracks:
            self._active = session_id
            self._flash = (session_id, monotonic())
            self.app._tag_host_redraw()

    def reveal_at(self, session_id: str, when: float) -> None:
        """Keep the conversation's card hidden until ``when`` (monotonic seconds): the start banner flies into it."""
        track = self._tracks.get(session_id)
        if track is not None:
            track.reveal_at = when
        else:
            self._reveal_at[session_id] = when

    # Which runs ------------------------------------------------------------------------------------------------
    def _states(self, now: float) -> list[QuestState]:
        """The runs on the card, oldest first: those running, and those that just ended (for a few seconds)."""
        prefs = get_pref()
        demo_level, agent_level = str(prefs.ceremony_demo), str(prefs.ceremony_agent)
        states: dict[str, QuestState] = {}
        for state in QUEST.running():
            track = self._tracks.get(state.session_id)
            if track is None or track.linger_until:
                level = level_for(state.demo, demo_level, agent_level)
                if level == "OFF":
                    self._tracks.pop(state.session_id, None)
                    continue
                # Every run starts as one line; a click opens it.
                track = self._tracks[state.session_id] = _Track(
                    folded=True, level=level, reveal_at=self._reveal_at.pop(state.session_id, 0.))
            states[state.session_id] = state
        for session_id, track in tuple(self._tracks.items()):
            if session_id in states:
                continue
            state = QUEST.state(session_id)
            if state is None or state.live or state.ended_reason == "cancelled":
                # Gone, running again, or stopped by the user (the card just goes).
                del self._tracks[session_id]
                continue
            if not track.linger_until:
                track.linger_until = now + FINISH_LINGER
            if now >= track.linger_until:
                del self._tracks[session_id]
                continue
            states[session_id] = state
        return sorted(states.values(), key=lambda state: state.started)

    def _notice(self, state: QuestState, track: _Track, now: float) -> None:
        """Tick what was just done, pop its note, play its sound; slide new objectives in."""
        objectives = state.objectives
        if track.first:
            track.first = False
        else:
            for item in completions(track.seen, objectives):
                track.ticked[item.id] = now
                self._note = _Note(state.session_id, objective_label(item), now)
                if not item.from_phase and bool(get_pref().quest_sound):
                    try:
                        SoundManager.get_instance().play_message(
                            "message_outputsuccess", event_key=f"quest:{state.session_id}:{item.id}:{item.ended:.2f}")
                    except Exception:  # noqa: BLE001 - a missing sound never stops the card
                        logger.exception("Objective sound failed")
            for item in objectives:
                if item.id not in track.seen:
                    track.appeared[item.id] = now
        track.seen = {item.id: item.status for item in objectives}

    # Drawing ---------------------------------------------------------------------------------------------------
    def draw(self) -> None:
        self.control_rects = {}
        self.visible = False
        if self._closed:
            return
        now = monotonic()
        states = self._states(now)
        for state in states:
            self._notice(state, self._tracks[state.session_id], now)
        if not states:
            self.anchor_rect = None
            self.debug_snapshot = {}
            self._active = ""
            self._hovered = False
            return
        ids = [state.session_id for state in states]
        if self._active not in ids:
            live = [state.session_id for state in states if state.live]
            self._active = (live or ids)[-1]
        state = next(item for item in states if item.session_id == self._active)
        track = self._tracks[state.session_id]
        app = self.app
        unit = header_unit(app.screen_scale)
        stage = self._stage(float(app.screen_width), float(app.screen_height))
        closing = closing_shot(app)
        folded = track.folded or closing
        lanes = HEARTBEAT.snapshot(state.session_id) if state.live else ()
        alert = alert_lane(lanes)
        # 进行中 3: one running task with nothing to say is a small ring in the corner; the pointer on it opens the
        # phases until it leaves.
        corner = folded and not closing and len(states) == 1 and alert is None and state.live
        slate = self._slate_ring(now)
        if corner and slate is not None and now >= self._peek_until:
            # R2: the director's slate carries the ring and the percentage; nothing stays in the corner.
            self.anchor_rect = slate
            self._hovered = False
            self.debug_snapshot = {"session": state.session_id, "sessions": ids, "corner": True, "in_slate": True,
                                   "percent": round(fraction(state) * 100), "rect": slate, "live": state.live}
            return
        if corner and now < self._peek_until:
            folded = corner = False
            peeking = True
        else:
            peeking = False
        alert_h = (ALERT_H + (ALERT_ACTIONS_H if alert.actions else 0.)) * unit if alert is not None else 0.
        most = max(0., (stage[3] - stage[1]) * MAX_SHARE - alert_h)
        width, height, layout, rows = self._measure(state, states, folded, unit, most)
        if corner:
            width, height = self._corner_size(state, unit)
        if alert is not None:
            height += alert_h
            if alert.actions:
                # Room for the three answers in every language, also on the one-line card.
                width = max(width, CARD_W * unit)
        x, y, offset = self._place(self._offsets.get(state.session_id, (0., 0.)), width, height, stage, unit)
        if offset != (0., 0.):
            self._offsets[state.session_id] = offset
        self.anchor_rect = (x, y, width, height)
        snapshot: dict = {"session": state.session_id, "sessions": ids, "folded": folded, "auto_folded": closing,
                          "corner": corner, "peeking": peeking, "percent": round(fraction(state) * 100),
                          "opened": track.opened, "rows_view": rows, "level": track.level,
                          "title": self._title(state), "live": state.live,
                          "rect": (x, y, width, height), "done": state.done, "total": state.total,
                          "rows": [(item.id, item.status) for item in state.objectives],
                          "heartbeat": {lane.lane: lane.state for lane in lanes},
                          "alert": (alert.lane, alert.state, lane_text(alert)) if alert is not None else None,
                          "workers": {item.id: [worker.name for worker in item.workers]
                                      for item in state.objectives if item.workers}}
        if _settlement_open(app):
            snapshot["hidden"] = "settlement"
            self.debug_snapshot = snapshot
            return
        if now < track.reveal_at:
            snapshot["hidden"] = "banner"
            self.debug_snapshot = snapshot
            return
        reduced = effects_policy.reduced_motion()
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1., width), max(1., height)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0, 0))
        try:
            if imgui.begin("##QuestTracker", False, _FLAGS):
                overlays = app.__dict__.get("overlay_manager")
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.FLOATING, owner=OWNER)
                self._beats = worst_by_actor(lanes)
                if corner:
                    self._draw_corner(state, (x, y, width, height), unit, now, reduced)
                else:
                    self._draw_card(state, states, track, layout, (x, y, width, height), folded, unit, now, reduced,
                                    rows, alert)
                self._hovered = imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS)
                if not self._hovered:
                    self._peek_blocked = False
                elif (corner or peeking) and not self._peek_blocked:
                    self._peek_until = now + PEEK_SECONDS
                if alert is not None:
                    self._draw_alert(imgui.get_window_draw_list(), state, alert, x, y + height, width, unit)
                self.control_rects["card"] = ((x, y), (x + width, y + height))
                self.visible = True
            else:
                self._hovered = False
            imgui.end()
        finally:
            imgui.pop_style_var(2)
        self._draw_note(stage, (x, y, width, height), unit, now, reduced, snapshot)
        snapshot["controls"] = sorted(self.control_rects)
        self.debug_snapshot = snapshot
        app._tag_host_redraw()

    def _stage(self, width: float, height: float) -> tuple[float, float, float, float]:
        """The free part of the 3D view (x_min, y_min, x_max, y_max) in Studio coordinates."""
        context = self.app.context
        try:
            x1, y1, x2, y2 = _safe_area(self.app, context)
            sx, sy = width / max(1., context.region.width), height / max(1., context.region.height)
            return x1 * sx, y1 * sy, x2 * sx, y2 * sy
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            safe = get_scene_content_rect(self.app)
            return safe.x_min, safe.y_min, safe.x_max, safe.y_max

    def _obstacles(self, stage: tuple[float, float, float, float]) -> list[tuple[float, float, float, float]]:
        rects: list[tuple[float, float, float, float]] = []
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            rects.extend(overlays.placement_obstacles(exclude_owners=(OWNER,)))
        presence = self.app.__dict__.get("agent_presence")
        bar = presence.demo.bar_rect if presence is not None else None
        if bar:
            rects.append(tuple(bar))
        area = max(1., (stage[2] - stage[0]) * (stage[3] - stage[1]))
        return [rect for rect in rects if rect[2] * rect[3] < area * .8]

    def _place(self, offset: tuple[float, float], width: float, height: float,
               stage: tuple[float, float, float, float], unit: float) -> tuple[float, float, tuple[float, float]]:
        """Top right of the stage, left of tall surfaces at its right edge and below short ones at its top; then the
        user's drag offset, kept inside the stage. Returns the place and the offset as kept."""
        x_min, y_min, x_max, y_max = stage
        margin = MARGIN * unit
        right, top = x_max - margin, y_min + margin
        obstacles = self._obstacles(stage)
        presence = self.app.__dict__.get("agent_presence")
        bar = presence.demo.bar_rect if presence is not None else None
        if bar and x_max - x_min < bar[2] + width + margin * 3:
            # The task bar stands at the stage's top-left: a stage too narrow for both keeps the card at its corner
            # (over the bar's end) rather than sending it down away from the ring the pointer opened it from.
            obstacles = [rect for rect in obstacles if tuple(rect) != tuple(bar)]
        stage_h = max(1., y_max - y_min)
        for ox, oy, ow, oh in obstacles:
            if oh >= stage_h * .5 and ox < right and ox + ow > right - width and oy < top + height and oy + oh > top:
                right = min(right, ox - margin * .5)
        for ox, oy, ow, oh in sorted(obstacles, key=lambda rect: rect[1]):
            if oh < stage_h * .5 and oy < y_min + stage_h * .5 and ox < right and ox + ow > right - width \
                    and oy < top + height and oy + oh > top:
                top = oy + oh + margin * .5
        x = max(x_min, min(right - width + offset[0], x_max - width))
        y = max(y_min, min(top + offset[1], y_max - height))
        return x, y, (x - (right - width), y - top) if offset != (0., 0.) else offset

    # Layout ----------------------------------------------------------------------------------------------------
    def _title(self, state: QuestState) -> str:
        return state.title or _T("Task", CEREMONY_TCTX)

    def _font(self, heavy: bool):
        fonts = self.app.font_manager
        return fonts.bold_font if heavy else fonts.medium_font

    def _width(self, text: str, size: float, heavy: bool = False) -> float:
        imgui.push_font(self._font(heavy), size)
        try:
            return imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()

    def _fit(self, text: str, size: float, room: float, heavy: bool = False) -> str:
        if room <= 0:
            return ""
        if self._width(text, size, heavy) <= room:
            return text
        while len(text) > 1 and self._width(text + "…", size, heavy) > room:
            text = text[:-1]
        return text + "…"

    def _text(self, dl, text: str, size: float, pos: tuple[float, float], color: int, heavy: bool = False) -> None:
        dl.add_text(self._font(heavy), size, pos, color, text)

    def _measure(self, state: QuestState, states: list[QuestState], folded: bool, unit: float,
                 most: float) -> tuple[float, float, list[_Line], tuple[float, float]]:
        """The card's size, its lines below the header (("row", objective), ("worker", worker), ("more", n)) and
        the rows' (shown height, whole height): at most ``most`` high in all, the rest scrolls."""
        tabs = TAB_H * unit if len(states) > 1 else 0.
        if folded:
            return FOLDED_W * unit, tabs + FOLDED_H * unit, [], (0., 0.)
        layout: list[tuple[str, Objective | Worker | int | None, float]] = []
        first, end = row_window(state.objectives, MAX_ROWS)
        if first:
            layout.append(("more", first, MORE_H * unit))
        for item in state.objectives[first:end]:
            layout.append(("row", item, ROW_H * unit))
            for worker in item.workers[:MAX_WORKERS]:
                layout.append(("worker", worker, WORKER_H * unit))
            if len(item.workers) > MAX_WORKERS:
                layout.append(("more", len(item.workers) - MAX_WORKERS, MORE_H * unit))
        if end < len(state.objectives):
            layout.append(("more", len(state.objectives) - end, MORE_H * unit))
        rows = sum(line[2] for line in layout)
        if not layout:
            return CARD_W * unit, tabs + HEADER_H * unit, layout, (0., 0.)
        room = max(ROW_H * unit * 2., most - tabs - HEADER_H * unit - PAD * unit)
        shown = min(rows, room)
        return CARD_W * unit, tabs + HEADER_H * unit + shown + PAD * unit, layout, (shown, rows)

    def _slate_ring(self, now: float) -> tuple[float, float, float, float] | None:
        """Where the director's slate drew the task's ring this frame or the last few; None when it did not."""
        overlay = self.app.__dict__.get("director_overlay")
        drawn = getattr(overlay, "slate_ring", None) if overlay is not None else None
        if not drawn or now - drawn[1] > SLATE_FRESH:
            return None
        return drawn[0]

    # The corner ring ------------------------------------------------------------------------------------------
    def _corner_size(self, state: QuestState, unit: float) -> tuple[float, float]:
        size = font_px(STRONG_NOTE, unit)
        text = f"{round(fraction(state) * 100)}%"
        return CORNER_PAD * 2 * unit + CORNER_R * 2 * unit + 9 * unit + self._width(text, size, True), CORNER_H * unit

    def _draw_corner(self, state: QuestState, rect: tuple[float, float, float, float], unit: float, now: float,
                     reduced: bool) -> None:
        """The ring and the percentage; a click keeps the phases open (the chevron folds them again)."""
        x, y, width, height = rect
        palette = task_style.colors()
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled((x, y + 4 * unit), (x + width, y + height + 6 * unit), task_style.col((0., 0., 0.), .25),
                           height * .5)
        dl.add_rect_filled((x, y), (x + width, y + height), task_style.col(palette["surface"]), height * .5)
        dl.add_rect((x, y), (x + width, y + height), task_style.col(palette["edge"]), height * .5,
                    thickness=max(1., unit))
        share = fraction(state)
        radius = CORNER_R * unit
        center = (x + CORNER_PAD * unit + radius, y + height * .5)
        task_style.ring(dl, center, radius, share, unit, spin=None if share > 0 or reduced else now)
        size = font_px(STRONG_NOTE, unit)
        text = f"{round(share * 100)}%"
        self._text(dl, text, size, (center[0] + radius + 9 * unit, y + (height - size) * .5),
                   task_style.col(palette["text"]), True)
        imgui.set_cursor_screen_pos((x, y))
        if imgui.invisible_button("##quest-corner", (max(1., width), max(1., height))):
            self.unfold(state.session_id)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Click to keep the phases open", QUEST_TCTX))
        self.control_rects["corner"] = ((x, y), (x + width, y + height))

    # The card --------------------------------------------------------------------------------------------------
    def _draw_card(self, state: QuestState, states: list[QuestState], track: _Track,
                   layout: list[tuple[str, Objective | Worker | int | None, float]],
                   rect: tuple[float, float, float, float], folded: bool, unit: float, now: float,
                   reduced: bool, rows: tuple[float, float] = (0., 0.), alert: LaneState | None = None) -> None:
        x, y, width, height = rect
        dl = imgui.get_window_draw_list()
        draw_framed_surface(dl, (x, y), (x + width, y + height), theme=get_theme(), unit=unit, rounding=16 * unit)
        if stopped(state):
            dl.add_rect((x, y), (x + width, y + height), _col(RED, .8), 16 * unit, thickness=1.5 * unit)
        flash = self._flash
        if flash is not None and flash[0] == state.session_id and now - flash[1] < FLASH_SECONDS:
            k = (now - flash[1]) / FLASH_SECONDS
            pulse = (.5 + .5 * math.sin(k * math.pi * 6.)) * (1. - k) if not reduced else 1. - k
            dl.add_rect((x - 2 * unit, y - 2 * unit), (x + width + 2 * unit, y + height + 2 * unit),
                        _col(GOLD, pulse), 18 * unit, thickness=3 * unit)
        top = y
        if len(states) > 1:
            self._draw_tabs(dl, states, x, top, width, unit)
            top += TAB_H * unit
        header_h = (FOLDED_H if folded else HEADER_H) * unit
        self._draw_header(dl, state, track, x, top, width, header_h, folded, unit, now, reduced)
        if alert is not None:
            # 心跳: a dot on the ring while a piece of the run is slow or not responding.
            radius = RING_R * unit * (FOLDED_RING if folded else 1.)
            center = (x + PAD * unit + radius * 1.7, top + header_h * .5 - radius * .7)
            dl.add_circle_filled(center, (BEAT_DOT + 1.5) * unit, _col((.07, .07, .09)))
            dl.add_circle_filled(center, BEAT_DOT * unit, _col(_STATE_TONES.get(alert.state, GOLD)))
        if folded or not layout:
            return
        cursor = top + header_h
        dl.add_line((x + PAD * unit, cursor), (x + width - PAD * unit, cursor), _col(WHITE, .12), max(1., unit))
        cursor += PAD * unit * .5
        shown, whole = rows
        imgui.set_cursor_screen_pos((x, cursor))
        # The rows scroll inside the card once they are taller than its share of the stage.
        flags = imgui.WindowFlags.NO_BACKGROUND
        if whole <= shown + .5:
            flags = flags | imgui.WindowFlags.NO_SCROLLBAR
        if imgui.begin_child("##quest-rows", (max(1., width), max(1., shown)), window_flags=flags):
            inner = imgui.get_window_draw_list()
            start = imgui.get_cursor_screen_pos()[1]
            line_y = start
            for kind, value, line_h in layout:
                if kind == "row" and isinstance(value, Objective):
                    if track.scroll_to_current and value.status == "in_progress" and whole > shown:
                        imgui.set_scroll_y(max(0., line_y - start - shown * .3))
                    self._draw_row(inner, state, track, value, x, line_y, width, line_h, unit, now, reduced)
                elif kind == "worker" and isinstance(value, Worker):
                    self._draw_worker(inner, state, value, x, line_y, width, line_h, unit, now, reduced)
                elif isinstance(value, int):
                    size = font_px(NOTE, unit)
                    self._text(inner, f"+{value}", size,
                               (x + (PAD + BOX + 12) * unit, line_y + (line_h - size) * .5), _col(MUTED, .8))
                line_y += line_h
            imgui.set_cursor_screen_pos((x, start + whole))
            imgui.dummy((1., 0.))
            self.debug_scroll = (float(imgui.get_scroll_y()), float(imgui.get_scroll_max_y()))
        imgui.end_child()
        track.scroll_to_current = False

    def _draw_tabs(self, dl, states: list[QuestState], x: float, y: float, width: float, unit: float) -> None:
        """One small tab per conversation running at once; the active one is lit."""
        gap = 4 * unit
        tab_w = (width - PAD * unit * 2 - gap * (len(states) - 1)) / len(states)
        size = font_px(CAPTION, unit)
        left = x + PAD * unit
        for index, state in enumerate(states):
            lo, hi = (left, y + 6 * unit), (left + tab_w, y + TAB_H * unit - 2 * unit)
            active = state.session_id == self._active
            imgui.set_cursor_screen_pos(lo)
            if imgui.invisible_button(f"##quest-tab-{index}", (max(1., tab_w), max(1., hi[1] - lo[1]))):
                self._active = state.session_id
            hovered = imgui.is_item_hovered()
            dl.add_rect_filled(lo, hi, _col(GOLD if active else WHITE, .22 if active else .08 + .06 * hovered),
                               8 * unit)
            ring = f"{state.done}/{state.total}" if state.total else ""
            label = self._fit(" ".join(part for part in (self._title(state), ring) if part), size,
                              tab_w - 14 * unit)
            self._text(dl, label, size, (lo[0] + 7 * unit, lo[1] + (hi[1] - lo[1] - size) * .5),
                       _col(WHITE if active else MUTED, 1. if active else .85))
            if not state.live:
                dl.add_circle_filled((hi[0] - 7 * unit, lo[1] + 7 * unit), 3 * unit, _col(GREEN))
            self.control_rects[f"tab:{state.session_id}"] = (lo, hi)
            left += tab_w + gap

    def _phase_parts(self, state: QuestState) -> tuple[str, str, tuple[float, float, float]]:
        """The gold phase word, the time left (or who is left), and the word's color."""
        if not state.live:
            if state.ended_status == "completed":
                return _T("Complete", QUEST_TCTX), "", GREEN
            word = REASON_WORDS.get(state.ended_reason, "")
            return _T("Task interrupted", CEREMONY_TCTX), _T(word, CEREMONY_TCTX) if word else "", RED
        if state.total and state.done == state.total:
            return _T("Complete", QUEST_TCTX), "", GREEN
        line = progress_line(PROGRESS.current(state.session_id), phase=state.phase or "analyze",
                             name_of=lambda key: self._hero_name(state.session_id, key, key))
        return line.phase, line.detail, GOLD

    def _draw_ring(self, dl, state: QuestState, center: tuple[float, float], radius: float, unit: float) -> None:
        total = state.total
        share = state.done / total if total else 0.
        dl.add_circle(center, radius, _col(WHITE, .16), 48, 4 * unit)
        if share > 0:
            start = -math.pi * .5
            dl.path_arc_to(center, radius, start, start + math.tau * share, 48)
            dl.path_stroke(_col(GREEN if share >= 1. else GOLD), 0, 4 * unit)
        text = f"{state.done}/{total}" if total else "…"
        size = font_px(CAPTION, unit)
        text_w = self._width(text, size, True)
        if text_w > radius * 1.7:
            size *= radius * 1.7 / text_w
            text_w = self._width(text, size, True)
        self._text(dl, text, size, (center[0] - text_w * .5, center[1] - size * .55), _col(WHITE), True)

    def _draw_header(self, dl, state: QuestState, track: _Track, x: float, y: float, width: float, height: float,
                     folded: bool, unit: float, now: float, reduced: bool) -> None:
        pad = PAD * unit
        radius = RING_R * unit * (FOLDED_RING if folded else 1.)
        center = (x + pad + radius, y + height * .5)
        self._draw_ring(dl, state, center, radius, unit)
        # The chevron folds and unfolds; the rest of the header drags the card.
        chevron = 30 * unit
        cx0 = x + width - pad - chevron
        imgui.set_cursor_screen_pos((x, y))
        imgui.invisible_button("##quest-drag", (max(1., cx0 - x), max(1., height)))
        drag_hovered = imgui.is_item_hovered()
        if imgui.is_item_activated():
            self._moved = False
        if imgui.is_item_active() and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 2.):
            delta = imgui.get_io().mouse_delta
            offset = self._offsets.get(state.session_id, (0., 0.))
            self._offsets[state.session_id] = (offset[0] + delta[0], offset[1] + delta[1])
            self._dragging = self._moved = True
        elif not imgui.is_item_active():
            self._dragging = False
        if imgui.is_item_deactivated() and not self._moved and track.folded:
            # A click (not a drag) on the one-line card, or on the phases the corner ring opened, keeps it open.
            self.unfold(state.session_id)
        if drag_hovered and not imgui.is_item_active():
            request_item_tooltip(_T("Click to open · drag to move" if folded else "Drag to move", QUEST_TCTX))
        self.control_rects["header"] = ((x, y), (cx0, y + height))
        imgui.set_cursor_screen_pos((cx0, y + (height - chevron) * .5))
        if imgui.invisible_button("##quest-fold", (chevron, chevron)):
            if track.folded:
                self.unfold(state.session_id)
            else:
                self.fold(state.session_id)
        hovered = imgui.is_item_hovered()
        if hovered:
            request_item_tooltip(_T("Show every objective" if folded else "Fold into one line (Esc)", QUEST_TCTX))
        self.control_rects["chevron"] = ((cx0, y + (height - chevron) * .5),
                                         (cx0 + chevron, y + (height + chevron) * .5))
        mid = (cx0 + chevron * .5, y + height * .5)
        arm = 6 * unit
        lift = arm * .5 * (1. if folded else -1.)
        color = _col(WHITE, 1. if hovered else .7)
        dl.add_line((mid[0] - arm, mid[1] - lift), (mid[0], mid[1] + lift), color, 2.5 * unit)
        dl.add_line((mid[0], mid[1] + lift), (mid[0] + arm, mid[1] - lift), color, 2.5 * unit)
        # Title and phase.
        left = center[0] + radius + 12 * unit
        room = cx0 - left - 8 * unit
        title_px, phase_px = font_px(SECTION_TITLE, unit), font_px(NOTE, unit)
        word, detail, tone = self._phase_parts(state)
        title = self._title(state)
        if folded:
            # The title first, then the phase word; the time left takes what is left (or goes).
            sep = 10 * unit
            word_w = self._width(word, phase_px, True) if word else 0.
            title_text = self._fit(title, title_px, max(room * .45, room - word_w - sep * 2), True)
            title_w = self._width(title_text, title_px, True)
            if word and title_w + sep + word_w > room:
                word = self._fit(word, phase_px, room - title_w - sep, True)
                word_w = self._width(word, phase_px, True) if word else 0.
            left_over = room - title_w - (word_w + sep if word else 0.) - sep
            detail_text = self._fit(detail, phase_px, left_over) if detail and left_over > phase_px * 3 else ""
            ty = y + (height - title_px) * .5
            self._text(dl, title_text, title_px, (left, ty), _col(WHITE), True)
            cursor = left + self._width(title_text, title_px, True) + sep
            py = y + (height - phase_px) * .5
            if word:
                self._text(dl, word, phase_px, (cursor, py), _col(tone), True)
                cursor += word_w + sep
            if detail_text:
                self._text(dl, detail_text, phase_px, (cursor, py), _col(MUTED))
            return
        ty = y + height * .5 - title_px - 1 * unit
        self._text(dl, self._fit(title, title_px, room, True), title_px, (left, ty), _col(WHITE), True)
        py = y + height * .5 + 4 * unit
        cursor = left
        if word:
            word_text = self._fit(word, phase_px, room, True)
            self._text(dl, word_text, phase_px, (cursor, py), _col(tone), True)
            cursor += self._width(word_text, phase_px, True)
        if detail:
            text = self._fit(("  ·  " if word else "") + detail, phase_px, left + room - cursor)
            self._text(dl, text, phase_px, (cursor, py), _col(MUTED))

    def _draw_box(self, dl, item: Objective, lo: tuple[float, float], side: float, unit: float, now: float,
                  ticked: float, reduced: bool, halted: bool = False) -> None:
        hi = (lo[0] + side, lo[1] + side)
        rounding = 5 * unit
        if item.status == "completed":
            grow = 1. if reduced or not ticked else min(1., (now - ticked) / TICK_SECONDS)
            pop = 1. + .35 * math.sin(math.pi * grow) if not reduced else 1.
            c = ((lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5)
            half = side * .5 * pop
            dl.add_rect_filled((c[0] - half, c[1] - half), (c[0] + half, c[1] + half), _col(GREEN), rounding)
            # The tick draws itself: down stroke, then up.
            a = (lo[0] + side * .22, lo[1] + side * .52)
            b = (lo[0] + side * .42, lo[1] + side * .72)
            d = (lo[0] + side * .8, lo[1] + side * .3)
            first = min(1., grow * 2.)
            dl.add_line(a, (a[0] + (b[0] - a[0]) * first, a[1] + (b[1] - a[1]) * first), _col(WHITE), 2.6 * unit)
            if grow > .5:
                second = (grow - .5) * 2.
                dl.add_line(b, (b[0] + (d[0] - b[0]) * second, b[1] + (d[1] - b[1]) * second), _col(WHITE),
                            2.6 * unit)
        elif item.status == "in_progress" and halted:
            # The run stopped on it: a still red box.
            dl.add_rect(lo, hi, _col(RED), rounding, thickness=2 * unit)
        elif item.status == "in_progress":
            pulse = .5 if reduced else .35 + .3 * (.5 + .5 * math.sin(effects_policy.animation_time(now) * 4.))
            dl.add_rect_filled(lo, hi, _col(GOLD, pulse), rounding)
            dl.add_rect(lo, hi, _col(GOLD), rounding, thickness=2 * unit)
        elif item.status == "cancelled":
            dl.add_rect(lo, hi, _col(GREY, .7), rounding, thickness=2 * unit)
            dl.add_line((lo[0] + side * .25, lo[1] + side * .5), (hi[0] - side * .25, lo[1] + side * .5),
                        _col(GREY), 2 * unit)
        else:
            dl.add_rect(lo, hi, _col(WHITE, .55), rounding, thickness=2 * unit)

    def _draw_row(self, dl, state: QuestState, track: _Track, item: Objective, x: float, y: float, width: float,
                  height: float, unit: float, now: float, reduced: bool) -> None:
        pad = PAD * unit
        appeared = track.appeared.get(item.id, 0.)
        slide = 1. if reduced or not appeared else min(1., (now - appeared) / SLIDE_SECONDS)
        dx = 24 * unit * (1. - slide) ** 2
        alpha = slide
        imgui.set_cursor_screen_pos((x, y))
        clicked = imgui.invisible_button(f"##quest-row-{item.id}", (max(1., width), max(1., height)))
        hovered = imgui.is_item_hovered()
        if hovered:
            dl.add_rect_filled((x + pad * .5, y), (x + width - pad * .5, y + height), _col(WHITE, .07), 8 * unit)
            request_item_tooltip(_T("Find it in the chat and select its objects", QUEST_TCTX))
        if clicked:
            self._open_in_chat(state, item)
        self.control_rects[f"row:{item.id}"] = ((x, y), (x + width, y + height))
        ticked = track.ticked.get(item.id, 0.)
        if ticked and now - ticked < .8 and not reduced:
            glow = 1. - (now - ticked) / .8
            dl.add_rect_filled((x + pad * .5, y), (x + width - pad * .5, y + height), _col(GREEN, .18 * glow),
                               8 * unit)
        side = BOX * unit
        left = x + pad + dx
        self._draw_box(dl, item, (left, y + (height - side) * .5), side, unit, now, ticked, reduced,
                       stopped(state))
        size = font_px(BODY, unit)
        time_text = clock_text(item.seconds) if item.status == "completed" and item.seconds > 0 else ""
        time_px = font_px(NOTE, unit)
        time_w = self._width(time_text, time_px) if time_text else 0.
        text_x = left + side + 12 * unit
        room = x + width - pad - text_x - (time_w + 10 * unit if time_text else 0.)
        label = self._fit(objective_label(item), size, room, item.status == "in_progress")
        done = item.status in ("completed", "cancelled")
        color = (MUTED if item.status == "completed" else GREY if item.status == "cancelled"
                 else GOLD if item.status == "in_progress" else WHITE)
        ty = y + (height - size) * .5
        self._text(dl, label, size, (text_x, ty), _col(color, alpha * (.85 if done else 1.)),
                   item.status == "in_progress")
        if done:
            strike = self._width(label, size)
            grow = 1. if reduced or not ticked else min(1., (now - ticked) / TICK_SECONDS)
            dl.add_line((text_x, ty + size * .55), (text_x + strike * grow, ty + size * .55),
                        _col(color, .8 * alpha), max(1., 1.5 * unit))
        if time_text:
            self._text(dl, time_text, time_px, (x + width - pad - time_w, y + (height - time_px) * .5),
                       _col(MUTED, alpha))

    def _hero_name(self, session_id: str, actor: str, fallback: str) -> str:
        member = CREW.member(session_id, actor) if actor else None
        speaker = member.speaker if member is not None else {}
        return display_speaker_name(speaker, active_locale()) if speaker.get("name") else fallback

    def _draw_worker(self, dl, state: QuestState, worker: Worker, x: float, y: float, width: float, height: float,
                     unit: float, now: float, reduced: bool) -> None:
        pad = PAD * unit
        left = x + pad + (BOX + 12) * unit
        side = AVATAR * unit
        center = (left + side * .5, y + height * .5)
        size = font_px(NOTE, unit)
        right_text = ""
        if worker.kind == "hero":
            name = self._hero_name(state.session_id, worker.actor, worker.name)
            texture = speaker_texture(worker.avatar) if worker.avatar else 0
            slot = DEMO.slot(state.session_id, worker.actor) if worker.actor else 0
            color = hero_color(slot or 1)
            if texture:
                dl.add_image_rounded(texture, (center[0] - side * .5, center[1] - side * .5),
                                     (center[0] + side * .5, center[1] + side * .5), (0., 0.), (1., 1.), _col(WHITE),
                                     side * .5)
            else:
                dl.add_circle_filled(center, side * .5, _col(color[:3]))
                letter = (name or "?")[:1].upper()
                letter_px = font_px(STRONG_NOTE, unit) * .85
                letter_w = self._width(letter, letter_px, True)
                self._text(dl, letter, letter_px, (center[0] - letter_w * .5, center[1] - letter_px * .55),
                           _col(WHITE), True)
            dl.add_circle(center, side * .5 + 1.5 * unit, _col(color[:3], .9), 0, 2 * unit)
            text = f"{name} · {worker.detail}" if worker.detail else name
            right_text = {"thinking": _T("Thinking", QUEST_TCTX), "done": _T("Done", GUIDE_TCTX),
                          "undone": _T("Undone by you", GUIDE_TCTX)}.get(worker.status, _T("Stopped", GUIDE_TCTX))
            beat = self._beats.get(worker.actor) if worker.actor and state.live else None
            if beat is not None:
                # 心跳: green while the hero answers, yellow when slow, red when it stopped answering.
                beat_tone = _STATE_TONES.get(beat.state, GREEN)
                dl.add_circle_filled((x + pad + BOX * .5 * unit, center[1]), BEAT_DOT * unit, _col(beat_tone))
                if beat.state == STALLED:
                    right_text = _T("Not responding", HEARTBEAT_TCTX)
                elif beat.state == SLOW:
                    right_text = _T("Quiet for {seconds} s", HEARTBEAT_TCTX).format(seconds=int(beat.quiet))
            if worker.status == "thinking" and not reduced:
                dot = .5 + .5 * math.sin(effects_policy.animation_time(now) * 5.)
                dl.add_circle_filled((center[0] + side * .42, center[1] + side * .38), 3.5 * unit, _col(GOLD, dot))
        else:
            radius = side * .4
            dl.add_circle(center, radius, _col(WHITE, .2), 24, 3 * unit)
            if worker.kind == "generation" and worker.progress > 0:
                start = -math.pi * .5
                dl.path_arc_to(center, radius, start, start + math.tau * min(1., worker.progress), 24)
                dl.path_stroke(_col(GOLD), 0, 3 * unit)
                right_text = f"{int(round(worker.progress * 100))}%"
            elif not reduced:
                spin = effects_policy.animation_time(now) * 4.
                dl.path_arc_to(center, radius, spin, spin + 1.6, 12)
                dl.path_stroke(_col(GOLD), 0, 3 * unit)
            message = "Generating · {name}" if worker.kind == "generation" else "Building · {name}"
            text = _T(message, QUEST_TCTX).format(name=worker.name)
        right_w = self._width(right_text, size) if right_text else 0.
        text_x = left + side + 10 * unit
        room = x + width - pad - text_x - (right_w + 10 * unit if right_text else 0.)
        ty = y + (height - size) * .5
        self._text(dl, self._fit(text, size, room), size, (text_x, ty), _col(WHITE, .92))
        if right_text:
            tone = GOLD if worker.kind != "hero" or worker.status == "thinking" else GREEN if worker.status == "done" \
                else GREY
            if worker.kind == "hero" and state.live and worker.actor in self._beats \
                    and self._beats[worker.actor].state in _STATE_TONES:
                tone = _STATE_TONES[self._beats[worker.actor].state]
            self._text(dl, right_text, size, (x + width - pad - right_w, ty), _col(tone))

    # The heartbeat line ----------------------------------------------------------------------------------------
    def _draw_alert(self, dl, state: QuestState, lane: LaneState, x: float, bottom: float, width: float,
                    unit: float) -> None:
        """At the card's foot: what is slow or not responding; when not responding, "Wait longer / Skip this step /
        End task"."""
        pad = PAD * unit
        tone = _STATE_TONES.get(lane.state, GOLD)
        actions_h = ALERT_ACTIONS_H * unit if lane.actions else 0.
        top = bottom - ALERT_H * unit - actions_h
        lo, hi = (x + pad, top + 2 * unit), (x + width - pad, top + ALERT_H * unit - 4 * unit)
        dl.add_rect_filled(lo, hi, _col(tone, .14), 8 * unit)
        dl.add_rect_filled(lo, (lo[0] + 4 * unit, hi[1]), _col(tone), 2 * unit)
        size = font_px(NOTE, unit)
        dot = (lo[0] + 16 * unit, (lo[1] + hi[1]) * .5)
        dl.add_circle_filled(dot, BEAT_DOT * unit, _col(tone))
        text_x = dot[0] + 12 * unit
        text = self._fit(lane_text(lane), size, hi[0] - text_x - 8 * unit)
        self._text(dl, text, size, (text_x, dot[1] - size * .55), _col(WHITE, .95))
        self.control_rects["alert"] = (lo, hi)
        if not lane.actions:
            return
        labels = (("wait", _T("Wait longer", HEARTBEAT_TCTX)), ("skip", _T("Skip this step", HEARTBEAT_TCTX)),
                  ("end", _T("End task", HEARTBEAT_TCTX)))
        gap = 6 * unit
        button_h = ALERT_ACTIONS_H * unit - 12 * unit
        button_w = (width - pad * 2 - gap * 2) / 3
        label_px = font_px(NOTE, unit)
        by = top + ALERT_H * unit + 2 * unit
        for index, (action, label) in enumerate(labels):
            blo = (x + pad + index * (button_w + gap), by)
            bhi = (blo[0] + button_w, by + button_h)
            imgui.set_cursor_screen_pos(blo)
            clicked = imgui.invisible_button(f"##quest-beat-{action}", (max(1., button_w), max(1., button_h)))
            hovered = imgui.is_item_hovered()
            primary = action == "wait"
            fill = _col(GOLD, 1. if hovered else .9) if primary else _col(WHITE, .14 if hovered else .08)
            dl.add_rect_filled(blo, bhi, fill, 8 * unit)
            fitted = self._fit(label, label_px, button_w - 10 * unit, True)
            label_w = self._width(fitted, label_px, True)
            ink = _col((.08, .08, .1)) if primary else _col(RED if action == "end" else WHITE, .95)
            self._text(dl, fitted, label_px, (blo[0] + (button_w - label_w) * .5, by + (button_h - label_px) * .5),
                       ink, True)
            self.control_rects[f"beat:{action}"] = (blo, bhi)
            if clicked:
                self.answer(state.session_id, lane.lane, action)

    def answer(self, session_id: str, lane: str, action: str) -> None:
        """The user's answer on a lane that stopped answering."""
        if action == WAIT:
            HEARTBEAT.wait_more(session_id, lane)
        elif action == SKIP:
            HEARTBEAT.skip(session_id, lane)
        else:
            HEARTBEAT.end(session_id)
        self.app._tag_host_redraw()

    # The completion note ---------------------------------------------------------------------------------------
    def _draw_note(self, stage: tuple[float, float, float, float], card: tuple[float, float, float, float],
                   unit: float, now: float, reduced: bool, snapshot: dict) -> None:
        note = self._note
        if note is None:
            return
        age = now - note.at
        if age >= NOTE_SECONDS:
            self._note = None
            return
        size = font_px(BODY, unit)
        text = self._fit(_T("Objective complete: {text}", QUEST_TCTX).format(text=note.text), size,
                         card[2] - 60 * unit, True)
        text_w = self._width(text, size, True)
        note_w, note_h = text_w + 52 * unit, size + 20 * unit
        enter = 1. if reduced else min(1., age / .18)
        leave = 1. if reduced else min(1., (NOTE_SECONDS - age) / .3)
        alpha = min(enter, leave)
        lift = 0. if reduced else 10 * unit * (1. - enter) + 8 * unit * (1. - leave)
        x, y, width, height = card
        top, left = y - note_h - 8 * unit, x + (width - note_w) * .5
        if top < stage[1]:
            # No room above the card: beside it, level with its header, where the stage has room; else below it.
            top = y + (min(height, HEADER_H * unit) - note_h) * .5
            if x - note_w - 10 * unit >= stage[0]:
                left = x - note_w - 10 * unit
            elif x + width + 10 * unit + note_w <= stage[2]:
                left = x + width + 10 * unit
            else:
                top = y + height + 8 * unit
        top -= lift
        snapshot["note"] = {"text": text, "rect": (left, top, note_w, note_h), "alpha": round(alpha, 3)}
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1., note_w), max(1., note_h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##QuestTrackerNote", False, _NOTE_FLAGS):
                dl = imgui.get_window_draw_list()
                dl.add_rect_filled((left, top), (left + note_w, top + note_h), _col((.08, .1, .09), .92 * alpha),
                                   note_h * .5)
                dl.add_rect((left, top), (left + note_w, top + note_h), _col(GREEN, .9 * alpha), note_h * .5,
                            thickness=2 * unit)
                dot = (left + 22 * unit, top + note_h * .5)
                dl.add_circle_filled(dot, 8 * unit, _col(GREEN, alpha))
                dl.add_line((dot[0] - 4 * unit, dot[1]), (dot[0] - 1 * unit, dot[1] + 3 * unit), _col(WHITE, alpha),
                            2 * unit)
                dl.add_line((dot[0] - 1 * unit, dot[1] + 3 * unit), (dot[0] + 4.5 * unit, dot[1] - 3.5 * unit),
                            _col(WHITE, alpha), 2 * unit)
                self._text(dl, text, size, (left + 38 * unit, top + (note_h - size) * .5), _col(WHITE, alpha), True)
            imgui.end()
        finally:
            imgui.pop_style_var()

    # A click on a row ------------------------------------------------------------------------------------------
    def _open_in_chat(self, state: QuestState, item: Objective) -> None:
        """Open the conversation at its task list and select what the objective's workers made."""
        app = self.app
        panel = app.__dict__.get("agent_panel")
        if panel is not None and panel.service.get_session(state.session_id) is not None:
            try:
                panel.reveal_task_list(state.session_id, "" if item.from_phase else item.id)
                panel._view.reveal_todo_list()
                app.select_active_panel(AIStudioPanelType.AI_AGENT)
            except (AttributeError, RuntimeError, ReferenceError):
                logger.exception("The tracker could not open the chat at its task list")
        names = set(item.objects)
        for worker in item.workers:
            member = CREW.member(state.session_id, worker.actor) if worker.kind == "hero" and worker.actor else None
            if member is not None:
                names |= member.made
        if not names:
            return

        def select(context: bpy.types.Context) -> None:
            objects = [obj for obj in context.view_layer.objects if obj.name in names]
            if not objects:
                return
            for other in context.selected_objects:
                other.select_set(False)
            for obj in objects:
                obj.select_set(True)
            context.view_layer.objects.active = objects[0]

        app.schedule_action(select)


__all__ = ["QuestTracker", "closing_shot", "completions", "objective_label", "row_window"]
