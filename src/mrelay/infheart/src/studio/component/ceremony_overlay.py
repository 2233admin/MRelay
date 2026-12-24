"""The task ceremony in the viewport: the start card when a chat run starts, the finish window when it ends.

The start card (启动 2, Full level only) says 新任务, names the task and what kind of run it is, and pops one empty
slot per result to come, with what is to make once the task list names it. It holds 1.5 s (a click skips it), then
shrinks and flies into the chat's task line (``agent/ui/task_line.py``), else into the corner ring
(``app.quest_tracker.anchor_rect``), or fades when there is neither or motion is reduced.

When a run ends its settlement is built (``agent/visibility/settlement.py``) and kept with the conversation, where
the chat shows it as a result card (``agent/ui/settlement_card.py``). Full opens the finish window by itself
(``finish_window.py``: 任务完成, three numbers, the works, 回放 / 保存回放; it closes after 15 s and folds into the
chat card); Simple shows a small "查看结算" pill for a while; Off leaves only the chat card. ✕, Esc or a click in the
scene close it sooner. A stopped run opens the interrupted window instead (``stop_window.py``: where it stopped on
the phase line, why, what is left, and 继续完成 / 兑换 Genesis CP / 重试; 继续完成 asks the same conversation to
finish the rest). A run the user stopped, or one whose turn ended with work left, pops nothing: the chat card says it.

Runs come from ``agent/visibility/ceremony.CEREMONY``; the runtime publishes starts and this overlay's
``run_finished_listeners`` entry publishes ends. Loot pictures are rendered on the Studio's modal TIMER (``tick``),
never while drawing: Blender 5.2+ forbids ``draw_view3d`` inside a draw callback.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import threading
import time
from time import monotonic
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from ..agent.roles.localization import active_locale
from ..agent.runtime import service as agent_service
from ..agent.speaker_identity import display_speaker_name
from ..agent.visibility.ceremony import (CEREMONY, MAX_LOOT, MAX_PORTRAITS, PORTRAIT_POP, START_LEAVE, Banner, Pill,
                                         RunEnd, RunStart, back_out, clock_text, estimate_span, first_gap,
                                         flight, level_for, loot_roots, made_names, place_band, pop, portrait_at,
                                         run_stats)
from ..agent.visibility.crew import CREW
from ..agent.visibility.demo import DEMO
from ..agent.visibility.director import DIRECTOR, Subject
from ..agent.visibility.journal import JOURNAL
from ..agent.visibility.quest import QUEST
from ..agent.visibility.replay_timeline import Chapter, chapters
from ..agent.visibility.run_estimates import ESTIMATES
from ..agent.visibility.run_progress import PROGRESS
from ..agent.visibility.settlement import ObjectiveRow, Settlement, build, loot_marks, stopped_at
from ..gui import effects_policy
from ..gui.app.themes import get_theme
from ..gui.camera_director import ease
from ..gui.hero_view_render import PanelCamera, PanelTarget, panel_look, read_main_view
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.run_progress_text import phase_word
from ..gui.scene_focus import _safe_area
from ..gui.scene_surfaces import draw_framed_surface, scene_button, scene_button_width
from ..gui.typography import ACTION, BODY, CARD_TITLE, NOTE, font_px
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import get_scene_content_rect
from .demo_player import hero_color
from .demo_replay import TaskReplay
from .finish_window import FinishWindowMixin
from .stop_window import StopWindowMixin
from ..agent.ui import task_style as style
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.ui.task_line import line_rect
from ...i18n import _T
from ...i18n.translations.ceremony import CONTEXT as CEREMONY_TCTX
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    from bpy.types import Context

    from ..agent.runtime.service import AgentService, RunFinishedEvent
    from ..panels.app import AIStudio

_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_NAV)
_OWNER = "scene:ceremony"

# Colors (RGB): the Simple pill's dot, gold for a finished run and red for a stopped one.
GOLD = (1., .824, .247)
RED = (1., .38, .38)
# Loot pictures are rendered this big (pixels).
LOOT_PIXELS = 160
# The page comes in over PAGE_IN.
PAGE_IN = .3
# A failed loot picture is retried after this long.
RETRY = 2.
# The start card (S8): its width, the heroes' faces over its top edge (a share of each face overhangs the card,
# neighbours overlap) and the phase bar's height.
START_W = 470.
HEAD = 56.
HEAD_OVER = .46
HEAD_OVERLAP = 7.
MAX_HEADS = 7
BAR_H = 32.



@dataclass(frozen=True)
class _Rect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def contains(self, point: tuple[float, float]) -> bool:
        return self.x_min <= point[0] <= self.x_max and self.y_min <= point[1] <= self.y_max


@dataclass(frozen=True)
class _Portrait:
    name: str
    avatar: str
    color: tuple[float, float, float, float]
    # An external agent's name for a hero running on it ("Codex"); "" for the Studio's own heroes.
    badge: str = ""
    key: str = ""


@dataclass
class _Loot:
    name: str
    camera: PanelCamera = field(default_factory=lambda: PanelCamera(0))
    target: PanelTarget = field(default_factory=PanelTarget)
    failed_until: float = 0.

    @property
    def texture(self) -> int:
        return self.target.texture_id if self.target.frames else 0


@dataclass(frozen=True)
class _Action:
    key: str
    label: str
    run: Callable[[], None]
    tooltip: str = ""
    enabled: bool = True


def _col(rgb: tuple[float, float, float], a: float) -> int:
    return imgui.get_color_u32((rgb[0], rgb[1], rgb[2], max(0., min(1., a))))



class CeremonyOverlay(FinishWindowMixin, StopWindowMixin):
    _window_flags = _FLAGS
    _rect_type = _Rect

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._window_reset(monotonic())
        self._closed = False
        self._banner: Banner | None = None
        self._start: RunStart | None = None
        self._pill: Pill | None = None
        # The settlement page on screen, when it came, and where it sits (placed once per stage and height).
        self._page: Settlement | None = None
        self._page_at = 0.
        self._page_place: tuple[tuple[float, ...], float] | None = None
        # Where the user dragged the finish window, from its own place (this window only).
        self._page_offset = (0., 0.)
        # The newest stopped run's reason and how many objectives it left (the slate's 还差 N 项).
        self.last_stop: tuple[str, int] = ("", 0)
        self._page_rect: _Rect | None = None
        self._replayable = False
        self._chapters: tuple[Chapter, ...] = ()
        # The heroes' bars gave way on a narrow, short stage: the line under the title names the MVP.
        self._mvp_in_line = False
        # Settlements of this Blender session by their key (the chat card reopens them; older ones come from the
        # conversation).
        self._settled: dict[str, Settlement] = {}
        self._loot: list[_Loot] = []
        # The settlement the pictures belong to (they stay after the window closes, for the chat card).
        self._loot_key = ""
        self.control_rects: dict[str, tuple] = {}
        self.debug_snapshot: dict = {}
        agent_service.run_finished_listeners.append(self._on_run_finished)

    @property
    def active(self) -> bool:
        """The start banner, the settlement page or its pill is on screen (other overlays may step aside)."""
        now = monotonic()
        return (self._page is not None or (self._banner is not None and self._banner.phase(now) != "gone")
                or (self._pill is not None and self._pill.phase(now) != "gone"))

    @property
    def settlement_open(self) -> bool:
        """The settlement page is open (the tracker card hides meanwhile)."""
        return self._page is not None

    @property
    def shows_end_buttons(self) -> bool:
        """The interrupted task's page is up with its own buttons: the director's end bar steps aside (the finish
        window leaves it in place)."""
        return self._page is not None and self._page.stopped

    def close(self) -> None:
        if self._on_run_finished in agent_service.run_finished_listeners:
            agent_service.run_finished_listeners.remove(self._on_run_finished)
        self._drop_loot()
        self._banner = self._page = self._pill = None
        self._closed = True

    # Runs ----------------------------------------------------------------------------------------------------
    @staticmethod
    def _on_run_finished(event: RunFinishedEvent) -> None:
        """The runtime's worker thread: only note the end; the settlement is built on the main thread."""
        try:
            CEREMONY.run_finished(event.session_id, monotonic(), event.status, title=event.title, reason=event.reason,
                                  provider=getattr(event, "provider", ""))
        except Exception:  # noqa: BLE001 - the runtime does not guard its listeners
            logger.exception("Task ceremony could not note a finished run")

    def _service(self) -> AgentService | None:
        panel = self.app.__dict__.get("agent_panel")
        return panel.service if panel is not None else None

    @staticmethod
    def _level(demo: bool) -> str:
        prefs = get_pref()
        return level_for(demo, str(prefs.ceremony_demo), str(prefs.ceremony_agent))

    def _accept(self, now: float) -> None:
        """Take the run events: a start shows its banner (Full); an end leaves a settlement and, by its level,
        opens the page (Full) or the pill (Simple)."""
        for event in CEREMONY.take():
            if isinstance(event, RunStart):
                self._on_start(event, now)
            else:
                self._on_end(event, now)

    def _on_start(self, event: RunStart, now: float) -> None:
        self._start = event
        if self._pill is not None and self._pill.session_id == event.session_id:
            self._pill = None
        full = self._level(event.demo) == "FULL"
        if self._page is not None and (full or self._page.session_id == event.session_id):
            # The conversation goes on (or a new banner needs the stage): its settlement stays in the chat.
            self.close_settlement()
        if full:
            self._banner = Banner("FULL", now, event.session_id, event.title)
            self._reveal_tracker(self._banner)

    def _reveal_tracker(self, banner: Banner) -> None:
        """The tracker card stays hidden until the banner has flown into it (or is gone)."""
        tracker = self.app.__dict__.get("quest_tracker")
        if tracker is not None:
            tracker.reveal_at(banner.session_id, banner.hold_until + START_LEAVE if not banner.closed else monotonic())

    def _on_end(self, event: RunEnd, now: float) -> None:
        if self._banner is not None and self._banner.session_id == event.session_id:
            self._banner = None
        settlement = self._settle(event)
        if settlement is None:
            return
        level = self._level(event.demo)
        self.last_stop = (settlement.reason, len(settlement.unfinished)) if settlement.stopped else ("", 0)
        if settlement.reason in ("cancelled", "unfinished"):
            # The user stopped it, or the turn ended with work left (the chat's card says 还差 N 项 · 继续): the chat
            # keeps its card, nothing pops up.
            return
        if level == "FULL":
            self._open(settlement, now)
        elif level == "SIMPLE":
            self._pill = Pill(settlement.session_id, settlement.key, now, settlement.stopped)

    def _settle(self, event: RunEnd) -> Settlement | None:
        """Build the run's settlement and keep it with the conversation; None for a run that did nothing."""
        session_id = event.session_id
        task = JOURNAL.current_task(session_id)
        steps = JOURNAL.steps(session_id, task)
        names = [name for name in made_names(steps, DIRECTOR.made()) if bpy.data.objects.get(name) is not None]
        roots = loot_roots(names, _parent_name)
        stats = run_stats(steps, len(roots), event)
        state = QUEST.state(session_id)
        if state is not None and event.started > 0 and state.started < event.started - 1.:
            state = None  # an earlier run's quest
        crew = CREW.get(session_id)
        ended = ESTIMATES.ended(session_id)
        parts = {name: root for name, root in zip(names, loot_roots_each(names))}
        marks = loot_marks(roots, steps, event.started, ended[0] if ended else stats.seconds,
                           ended[1] if ended else None, root_of=lambda name: parts.get(name, name),
                           agent_of=lambda step: self._maker_badge(step.actor, step.session_id))
        settlement = build(event, stats, state, steps, loot=roots, loot_total=len(roots), marks=marks,
                           heroes=len(crew.members) if crew is not None else 0,
                           mvp_name=self._hero_name(session_id, stats.mvp, stats.mvp_speaker),
                           name_of=lambda actor, speaker: self._hero_name(session_id, actor, speaker),
                           task=task, at=time.time())
        if not settlement.worth_showing:
            return None
        service = self._service()
        key = service.remember_settlement(session_id, settlement.to_dict()) if service is not None else ""
        settlement = replace(settlement, key=key or f"{session_id}:{event.at:.3f}")
        self._settled[settlement.key] = settlement
        for old in tuple(self._settled)[:-20]:
            self._settled.pop(old, None)
        return settlement

    @staticmethod
    def _hero_name(session_id: str, actor: str, speaker: dict | None) -> str:
        if not actor:
            return ""
        if speaker and speaker.get("name"):
            return display_speaker_name(speaker, active_locale())
        member = CREW.member(session_id, actor)
        return member.name if member is not None else ""

    # The page's lifetime -----------------------------------------------------------------------------------------
    def open_settlement(self, session_id: str, key: str) -> bool:
        """Open a run's settlement again (the chat card's "查看结算", the pill)."""
        settlement = self._settled.get(key)
        if settlement is None or settlement.session_id != session_id:
            service = self._service()
            session = service.get_session(session_id) if service is not None else None
            data = session.settlements.get(key) if session is not None else None
            settlement = Settlement.from_dict(dict(data, session_id=session_id)) if data else None
        if settlement is None:
            return False
        if self._banner is not None:
            self._banner.close()
            self._reveal_tracker(self._banner)
        self._open(settlement, monotonic())
        return True

    def close_settlement(self) -> None:
        """Close the page or window; the works' pictures stay for the chat's result card."""
        self._page = None
        self._page_rect = None
        self._clock.closing = None

    def scene_pressed(self, position: tuple[float, float] | None, *, ui_blocked: bool) -> None:
        """A left press passed to the 3D scene (no Studio surface under it) closes the page; the scene still gets it."""
        overlays = self.app.__dict__.get("overlay_manager")
        if (self._page is None or ui_blocked or position is None or monotonic() - self._page_at < PAGE_IN
                or (self._page_rect is not None and self._page_rect.contains(position))
                or (overlays is not None and overlays.native_popup_active)):
            return
        self.close_settlement()

    def escape(self) -> bool:
        """Esc closes the settlement page (wherever the pointer is); False when it is not open."""
        overlays = self.app.__dict__.get("overlay_manager")
        if self._page is None or imgui.get_io().want_text_input or (overlays is not None and overlays.escape_owned):
            return False
        self.close_settlement()
        return True

    def _open(self, settlement: Settlement, now: float) -> None:
        same = self._loot_key == settlement.key
        if not same:
            self._drop_loot()
        self._loot_key = settlement.key
        self._page, self._page_at, self._page_place, self._page_rect = settlement, now, None, None
        self._page_offset = (0., 0.)
        self._window_reset(now)
        self._pill = None
        session_id = settlement.session_id
        self._replayable = (settlement.task >= 0 and JOURNAL.latest(session_id) == settlement.task
                            and TaskReplay.replayable(session_id) > 0)
        self._chapters = chapters(JOURNAL.steps(session_id, settlement.task)) if self._replayable else ()
        if not settlement.stopped and not same:
            self._loot = [_Loot(name) for name in settlement.loot if bpy.data.objects.get(name) is not None][:MAX_LOOT]

    # TIMER -----------------------------------------------------------------------------------------------------
    def tick(self, context: Context) -> None:
        """Note each running task's first estimate, and render one loot picture that is still missing."""
        if self._closed or threading.current_thread() is not threading.main_thread():
            return
        for run in CEREMONY.running():
            progress = PROGRESS.current(run.session_id)
            if progress is not None and progress.remaining:
                low, high = progress.remaining
                CEREMONY.note_estimate(run.session_id, progress.elapsed + (low + high) * .5)
        now = monotonic()
        loot = next((item for item in self._loot if not item.target.frames and now >= item.failed_until), None)
        if loot is None or bpy.data.objects.get(loot.name) is None:
            return
        try:
            if context.space_data is None or context.space_data.type != "VIEW_3D":
                return
        except (AttributeError, ReferenceError):
            return
        try:
            size = (LOOT_PIXELS, LOOT_PIXELS)
            loot.camera.step(Subject(objects=(loot.name,)), "act", size, read_main_view(context), 0., reduced=True)
            loot.target.render(context, size, loot.camera, panel_look(context.space_data))
        except Exception:  # noqa: BLE001 - a missing picture leaves its tile plain; the TIMER goes on
            loot.failed_until = now + RETRY
            logger.exception("Task ceremony loot picture failed")

    def _drop_loot(self) -> None:
        for item in self._loot:
            item.target.free()
        self._loot = []
        self._loot_key = ""

    # Drawing -------------------------------------------------------------------------------------------------
    def draw(self) -> None:
        if self._closed:
            return
        now = monotonic()
        self._accept(now)
        self.control_rects = {}
        if self._banner is not None and self._banner.phase(now) == "gone":
            self._banner = None
        if self._pill is not None and self._pill.phase(now) == "gone":
            self._pill = None
        if self._banner is None and self._page is None and self._pill is None:
            self.debug_snapshot = {}
            return
        app = self.app
        unit = header_unit(app.screen_scale)
        stage = self._stage(float(app.screen_width), float(app.screen_height))
        reduced = effects_policy.reduced_motion()
        snapshot: dict = {}
        overlays = app.__dict__.get("overlay_manager")
        if overlays is not None and overlays.native_popup_active:
            # A menu or dialog is open: the ceremony waits behind it (the banner's clock goes on).
            snapshot["hidden"] = True
            self.debug_snapshot = snapshot
            return
        if self._page is not None:
            if self._page.stopped:
                self._draw_stop_window(self._page, now, unit, stage, reduced, snapshot)
            else:
                self._draw_window(self._page, now, unit, stage, reduced, snapshot)
        if self._banner is not None:
            self._draw_banner(self._banner, now, unit, stage, reduced, snapshot)
        if self._pill is not None:
            self._draw_pill(self._pill, now, unit, stage, snapshot)
        snapshot["controls"] = sorted(self.control_rects)
        self.debug_snapshot = snapshot
        app._tag_host_redraw()

    def _stage(self, width: float, height: float) -> _Rect:
        """The free part of the 3D view in Studio coordinates (as the camera director's overlay frames it)."""
        context = self.app.context
        try:
            x1, y1, x2, y2 = _safe_area(self.app, context)
            sx, sy = width / max(1., context.region.width), height / max(1., context.region.height)
            return _Rect(x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            safe = get_scene_content_rect(self.app)
            return _Rect(safe.x_min, safe.y_min, safe.x_max, safe.y_max)

    # Text ------------------------------------------------------------------------------------------------------
    def _font(self, heavy: bool):
        fonts = self.app.font_manager
        return fonts.bold_font if heavy else fonts.medium_font

    def _width(self, text: str, size: float, heavy: bool = True) -> float:
        imgui.push_font(self._font(heavy), size)
        try:
            return imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()

    def _text(self, dl, text: str, size: float, pos: tuple[float, float], color: int, heavy: bool = True) -> None:
        dl.add_text(self._font(heavy), size, pos, color, text)

    def _fit(self, text: str, size: float, room: float, heavy: bool = True) -> str:
        if self._width(text, size, heavy) <= room:
            return text
        while len(text) > 1 and self._width(text + "…", size, heavy) > room:
            text = text[:-1]
        return text + "…"

    def _spaced(self, dl, text: str, size: float, spacing: float, center: tuple[float, float], color: int) -> float:
        """Letter-spaced text centred on ``center`` (the ribbon, the stamp); returns its width."""
        widths = [self._width(char, size) for char in text]
        total = sum(widths) + spacing * max(0, len(text) - 1)
        x = center[0] - total * .5
        for char, char_width in zip(text, widths):
            self._text(dl, char, size, (x, center[1] - size * .5), color)
            x += char_width + spacing
        return total

    def _publish(self) -> None:
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            overlays.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER)

    def _blocks(self, stage: _Rect, column: tuple[float, float]) -> list[tuple[float, float]]:
        """Vertical spans of the stage's centre column that other surfaces cover (the demo's stage bar, the camera
        director's bar, the card hand, guide cards...), from the overlay manager's last frame."""
        rects: list[tuple[float, float, float, float]] = []
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            rects.extend(overlays.placement_obstacles(exclude_owners=(_OWNER,)))
        presence = self.app.__dict__.get("agent_presence")
        bar = presence.demo.bar_rect if presence is not None else None
        if bar:
            rects.append(tuple(bar))
        stage_area = max(1., (stage.x_max - stage.x_min) * (stage.y_max - stage.y_min))
        blocks = []
        for x, y, w, h in rects:
            if w * h >= stage_area * .8:
                continue  # a host window as big as the stage is not in the way
            if x < column[1] and x + w > column[0] and y < stage.y_max and y + h > stage.y_min:
                blocks.append((y, y + h))
        return blocks

    # The start banner ------------------------------------------------------------------------------------------
    def _portraits(self, session_id: str) -> list[_Portrait]:
        """The heroes on this task: the crew when one works, else the conversation's own hero; then the heroes it
        handed to external agents (ACP: Codex, Claude…), each wearing its agent's name."""
        portraits: list[_Portrait] = []
        crew = CREW.get(session_id)
        if crew is not None and crew.members:
            for index, member in enumerate(crew.members[:MAX_PORTRAITS]):
                speaker = member.speaker or {}
                name = display_speaker_name(speaker, active_locale()) if speaker.get("name") else member.name
                portraits.append(_Portrait(name, str(speaker.get("avatar", "")),
                                           tuple(hero_color(DEMO.slot(session_id, member.actor) or index + 1))))
        else:
            island = self.app.__dict__.get("activity_island")
            name, avatar = island.actor_for(session_id) if island is not None else ("", "")
            if name or avatar:
                portraits.append(_Portrait(name, avatar, tuple(hero_color(1))))
        for child_id, agent in self._external_heroes(session_id):
            if len(portraits) >= MAX_PORTRAITS * 2:
                break
            portraits.append(_Portrait(agent, "", tuple(hero_color(len(portraits) + 1)), badge=agent, key=child_id))
        return portraits

    def _external_heroes(self, session_id: str) -> list[tuple[str, str]]:
        """(session, agent name) of the heroes this task runs on external agents, oldest first."""
        service = self._service()
        if service is None or not session_id:
            return []
        try:
            children = service.get_children(session_id)
        except Exception:
            return []
        heroes = []
        for child in children:
            if getattr(child, "kind", "") == "subagent" and getattr(child, "acp_agent", ""):
                heroes.append((child.id, self._agent_name(child.acp_agent)))
        return heroes

    def _agent_name(self, key: str) -> str:
        """An external agent's name as the model picker shows it ("Codex"), else its key."""
        service = self._service()
        try:
            profile = service.acp_profiles().get(key) if service is not None else None
        except Exception:
            profile = None
        return profile.name if profile is not None else key

    def _maker_badge(self, actor: str, session_id: str) -> str:
        """The external agent's name when an ACP hero made it (its own session, or the actor that names it)."""
        service = self._service()
        if service is None:
            return ""
        for key in (actor, session_id):
            session = service.get_session(key) if key else None
            agent = getattr(session, "acp_agent", "") if session is not None else ""
            if agent and getattr(session, "kind", "") == "subagent":
                return self._agent_name(agent)
        return ""

    def _start_line(self, banner: Banner, portraits: int) -> str:
        start = self._start
        parts = [_T("Demo", CEREMONY_TCTX) if start is not None and start.demo else _T("Agent", CEREMONY_TCTX)]
        heroes = max(start.heroes if start is not None else 0, portraits)
        if heroes > 1:
            parts.append(_T("{count} heroes", CEREMONY_TCTX).format(count=heroes))
        progress = PROGRESS.current(banner.session_id)
        if progress is not None and progress.remaining:
            kind, low, high = estimate_span(*progress.remaining)
            if kind == "seconds":
                parts.append(_T("About {seconds} s", CEREMONY_TCTX).format(seconds=low))
            elif low == high:
                parts.append(_T("About {minutes} min", CEREMONY_TCTX).format(minutes=low))
            else:
                parts.append(_T("About {low}–{high} min", CEREMONY_TCTX).format(low=low, high=high))
        return " · ".join(parts)

    def _tracker_anchor(self) -> tuple[float, float, float, float] | None:
        tracker = self.app.__dict__.get("quest_tracker")
        rect = tracker.anchor_rect if tracker is not None else None
        if not rect or rect[2] <= 0 or rect[3] <= 0:
            return None
        return float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])

    def _start_anchor(self, session_id: str) -> tuple[float, float, float, float] | None:
        """Where the start card flies: the chat's task line when the chat shows it, else the tracker's ring (in the
        slate or the corner)."""
        return line_rect(session_id) or self._tracker_anchor()

    def _blocks_of(self, banner: Banner, heroes: int) -> list[tuple[str, float]]:
        """The start card's bar (S8): 分析 · 建模生成 · 收尾, each as wide as its share of the user's past runs."""
        start = self._start
        shares = ESTIMATES.shares(demo=bool(start is not None and start.demo), heroes=max(1, heroes))
        words = (phase_word("analyze"), phase_word("build"), phase_word("finish"))
        return [(word, share) for word, share in zip(words, shares)]

    def _draw_banner(self, banner: Banner, now: float, unit: float, stage: _Rect, reduced: bool,
                     snapshot: dict) -> None:
        """The start card (S8): the heroes' faces peek over its top edge, 新任务, the title, what kind of run, and one
        big bar whose blocks are the phases by share, the first one working; it holds, then flies into the task's
        line or ring."""
        palette = style.colors()
        age = 9. if reduced else banner.age(now)
        leave = banner.leave(now)
        anchor = None if reduced else self._start_anchor(banner.session_id)
        width = stage.x_max - stage.x_min
        cx = (stage.x_min + stage.x_max) * .5
        kick_px, title_px, sub_px, bar_px = (font_px(NOTE, unit), font_px(CARD_TITLE, unit), font_px(BODY, unit),
                                             font_px(BODY, unit))
        portraits = self._portraits(banner.session_id)
        sub = self._start_line(banner, len(portraits))
        blocks = self._blocks_of(banner, len(portraits))
        head = HEAD * unit if portraits else 0.
        overhang = head * HEAD_OVER
        box_w = min(width * .92, max(START_W * unit, 0.))
        room = box_w - 44 * unit
        title = self._fit(banner.title or _T("Task", CEREMONY_TCTX), title_px, room)
        sub = self._fit(sub, sub_px, room, heavy=False) if sub else ""
        kicker = _T("New task", CEREMONY_TCTX)
        top_pad = (head - overhang + 12 * unit) if portraits else 22 * unit
        bar_h = BAR_H * unit
        body_h = (top_pad + kick_px * 1.3 + 4 * unit + title_px * 1.25 + (6 * unit + sub_px * 1.3 if sub else 0.)
                  + 16 * unit + bar_h + 18 * unit)
        band_h = overhang + body_h
        if banner.top is None:
            # Placed once as it comes, in the tallest free gap of the stage's centre column.
            column = (cx - box_w * .5, cx + box_w * .5)
            banner.top = place_band(stage.y_min + 8 * unit, stage.y_max - 8 * unit, self._blocks(stage, column), band_h)
        top = banner.top
        box = _Rect(cx - box_w * .5, top, cx + box_w * .5, top + band_h)
        rect, card_alpha = flight((box.x_min, box.y_min, box.x_max, box.y_max), anchor, leave)
        flying = anchor is not None and leave > 0.
        enter = 1. if reduced else ease(pop(age, 0., .25))
        alpha = (1. if flying else card_alpha) * enter
        snapshot["banner"] = {"phase": banner.phase(now), "title": banner.title, "age": round(banner.age(now), 2),
                              "portraits": len(portraits), "heads": [item.name for item in portraits],
                              "badges": [item.badge for item in portraits if item.badge],
                              "blocks": [(word, round(share, 3)) for word, share in blocks], "sub": sub,
                              "leave": round(leave, 3), "box": (box.x_min, box.y_min, box.x_max, box.y_max),
                              "flying": flying, "rect": tuple(round(value, 1) for value in rect), "anchor": anchor}
        if banner.age(now) < .05 and not imgui.get_io().want_text_input:
            # Come to the front once as it appears, unless the user is typing (focus would end their typing).
            imgui.set_next_window_focus()
        imgui.set_next_window_pos((box.x_min, box.y_min), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1., box_w), max(1., band_h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##TaskCeremonyBanner", False, _FLAGS):
                self._publish()
                dl = imgui.get_foreground_draw_list() if flying else imgui.get_window_draw_list()
                if flying:
                    self._draw_flight(dl, rect, card_alpha, title, title_px, unit)
                else:
                    dl.push_clip_rect((stage.x_min, stage.y_min), (stage.x_max, stage.y_max), False)
                    try:
                        lift = 0. if reduced else 12 * unit * (1. - enter)
                        card = _Rect(box.x_min, box.y_min + overhang + lift, box.x_max, box.y_max + lift)
                        # A soft shadow all round (no offset plate, no band along the top: S8 is one clean card).
                        for spread, level in ((14., .05), (9., .08), (5., .11), (2., .14)):
                            grow = spread * unit
                            dl.add_rect_filled((card.x_min - grow, card.y_min - grow * .4),
                                               (card.x_max + grow, card.y_max + grow),
                                               style.col((0., 0., 0.), level * alpha), (18 + spread) * unit)
                        dl.add_rect_filled((card.x_min, card.y_min), (card.x_max, card.y_max),
                                           style.col(palette["surface"], alpha), 18 * unit)
                        dl.add_rect((card.x_min, card.y_min), (card.x_max, card.y_max),
                                    style.col(palette["edge"], alpha), 18 * unit, thickness=max(1., unit))
                        y = card.y_min + top_pad
                        self._spaced(dl, kicker, kick_px, 3 * unit, (cx, y + kick_px * .65),
                                     style.col(palette["muted"], alpha))
                        y += kick_px * 1.3 + 4 * unit
                        self._text(dl, title, title_px, (cx - self._width(title, title_px) * .5, y),
                                   style.col(palette["text"], alpha))
                        y += title_px * 1.25
                        if sub:
                            y += 6 * unit
                            self._text(dl, sub, sub_px, (cx - self._width(sub, sub_px, False) * .5, y),
                                       style.col(palette["muted"], alpha), heavy=False)
                            y += sub_px * 1.3
                        y += 16 * unit
                        self._draw_phase_bar(dl, blocks, card.x_min + 22 * unit, y, box_w - 44 * unit, bar_h, bar_px,
                                             age, now, unit, alpha, reduced)
                        if portraits:
                            self._draw_heads(dl, portraits, cx, box.y_min + lift, head, age, unit, alpha, reduced)
                    finally:
                        dl.pop_clip_rect()
                if (banner.phase(now) == "show" and imgui.is_window_hovered()
                        and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
                    banner.skip(now)
                    self._reveal_tracker(banner)
                self.control_rects["banner"] = ((box.x_min, box.y_min), (box.x_max, box.y_max))
            imgui.end()
        finally:
            imgui.pop_style_var()

    def _draw_heads(self, dl, portraits: list[_Portrait], cx: float, top: float, side: float, age: float,
                    unit: float, alpha: float, reduced: bool) -> None:
        """The heroes' faces in a row over the card's top edge, popping in one after another; "+N" for the rest.
        A hero on an external agent wears that agent's name under its face."""
        palette = style.colors()
        shown = portraits if len(portraits) <= MAX_HEADS else portraits[:MAX_HEADS - 1]
        extra = len(portraits) - len(shown)
        count = len(shown) + (1 if extra else 0)
        step = side - HEAD_OVERLAP * 2 * unit
        x = cx - (side + step * (count - 1)) * .5
        badges: list[tuple[float, float, str, float]] = []
        ring = 3 * unit
        for index in range(count):
            t = 1. if reduced else back_out(pop(age, portrait_at(index), PORTRAIT_POP))
            k = min(1., max(0., t))
            if t > 0.:
                center = (x + side * .5, top + side * .5)
                radius = side * .5 * (.6 + .4 * t)
                dl.add_circle_filled((center[0], center[1] + 5 * unit), radius + ring, style.col((0., 0., 0.), .3 * k * alpha), 40)
                dl.add_circle_filled(center, radius + ring, style.col(palette["surface"], k * alpha), 40)
                if index < len(shown):
                    item = shown[index]
                    texture = speaker_texture(item.avatar or "illustrations/agent/avatar")
                    if texture:
                        dl.add_image_rounded(texture, (center[0] - radius, center[1] - radius),
                                             (center[0] + radius, center[1] + radius), (0., 0.), (1., 1.),
                                             style.col((1., 1., 1.), k * alpha), radius)
                    else:
                        dl.add_circle_filled(center, radius, style.col(palette["raised"], k * alpha), 40)
                    if item.badge:
                        badges.append((center[0], center[1] + radius, item.badge, k))
                else:
                    dl.add_circle_filled(center, radius, style.col(palette["raised_hover"], k * alpha), 40)
                    word = f"+{extra}"
                    size = font_px(BODY, unit)
                    self._text(dl, word, size, (center[0] - self._width(word, size) * .5, center[1] - size * .55),
                               style.col(palette["text"], k * alpha))
            x += step
        size = font_px(NOTE, unit) * .9
        for bx, by, word, k in badges:
            self._badge(dl, word, (bx, by), size, unit, k * alpha)

    def _badge(self, dl, word: str, center: tuple[float, float], size: float, unit: float, alpha: float) -> None:
        """A small pill with an external agent's name ("Codex"), centred on ``center``."""
        palette = style.colors()
        text_w = self._width(word, size)
        w, h = text_w + 12 * unit, size + 6 * unit
        lo = (center[0] - w * .5, center[1] - h * .5)
        hi = (lo[0] + w, lo[1] + h)
        dl.add_rect_filled(lo, hi, style.col(palette["chip"], alpha), h * .5)
        dl.add_rect(lo, hi, style.col(palette["chip_edge"], alpha), h * .5, thickness=max(1., unit))
        self._text(dl, word, size, (lo[0] + 6 * unit, lo[1] + 3 * unit), style.col(palette["text"], alpha))

    def _draw_phase_bar(self, dl, blocks: list[tuple[str, float]], x: float, y: float, width: float, height: float,
                        size: float, age: float, now: float, unit: float, alpha: float, reduced: bool) -> None:
        """One big bar, a block per phase as wide as its share, the phase's word inside; the first (working) block
        breathes and a light runs across it."""
        tones = style.phase_tones()
        gap = 2 * unit
        rounding = 10 * unit
        total = sum(share for _word, share in blocks) or 1.
        room = width - gap * (len(blocks) - 1)
        grow = 1. if reduced else ease(pop(age, .15, .45))
        left = x
        for index, (word, share) in enumerate(blocks):
            w = room * share / total
            lo, hi = (left, y), (left + w * grow, y + height)
            flags = (imgui.DrawFlags.ROUND_CORNERS_LEFT if index == 0 else imgui.DrawFlags.ROUND_CORNERS_RIGHT
                     if index == len(blocks) - 1 else imgui.DrawFlags.ROUND_CORNERS_NONE)
            if len(blocks) == 1:
                flags = imgui.DrawFlags.ROUND_CORNERS_ALL
            level = 1.
            if index == 0 and not reduced:
                level = .82 + .18 * (.5 + .5 * math.sin(now * math.tau / 1.4))
            dl.add_rect_filled(lo, hi, style.col(tones[min(index, 2)], alpha * level), rounding, flags)
            if index == 0 and not reduced and hi[0] - lo[0] > 8 * unit:
                band = (hi[0] - lo[0]) * .4
                t = (now % 2.) / 2.
                bx = lo[0] - band + (hi[0] - lo[0] + band) * ease(t)
                dl.push_clip_rect(lo, hi, True)
                white, clear = style.col((1., 1., 1.), .22 * alpha), style.col((1., 1., 1.), 0.)
                dl.add_rect_filled_multi_color((bx, lo[1]), (bx + band * .5, hi[1]), clear, white, white, clear)
                dl.add_rect_filled_multi_color((bx + band * .5, lo[1]), (bx + band, hi[1]), white, clear, clear, white)
                dl.pop_clip_rect()
            shown = self._fit(word, size, w - 12 * unit) if w > 24 * unit else ""
            if shown and grow > .95:
                text_w = self._width(shown, size)
                self._text(dl, shown, size, (left + (w - text_w) * .5, y + (height - size) * .5),
                           style.col((1., 1., 1.), alpha))
            left += w + gap

    def _draw_flight(self, dl, rect: tuple[float, float, float, float], alpha: float, title: str, title_px: float,
                     unit: float) -> None:
        """The start card on its way into the chat's task line: it shrinks into it with the title."""
        palette = style.colors()
        x0, y0, x1, y1 = rect
        dl.add_rect_filled((x0, y0), (x1, y1), style.col(palette["surface"], alpha), 12 * unit)
        dl.add_rect((x0, y0), (x1, y1), style.col(palette["edge"], alpha), 12 * unit, thickness=max(1., unit))
        size = max(font_px(NOTE, unit), min(title_px, (y1 - y0) * .42))
        shown = self._fit(title, size, max(1., x1 - x0 - 16 * unit))
        width = self._width(shown, size)
        dl.push_clip_rect((x0, y0), (x1, y1), True)
        self._text(dl, shown, size, ((x0 + x1 - width) * .5, (y0 + y1 - size) * .5),
                   style.col(palette["text"], alpha))
        dl.pop_clip_rect()

    # The settlement page -----------------------------------------------------------------------------------------
    def _subline(self, page: Settlement) -> str:
        parts = [_T("Demo", CEREMONY_TCTX) if page.demo else _T("Agent", CEREMONY_TCTX)]
        if page.heroes > 1:
            parts.append(_T("{count} heroes", CEREMONY_TCTX).format(count=page.heroes))
        if page.stopped:
            current = stopped_at(page)
            if current is not None:
                parts.append(_T("Stopped at “{name}”", CEREMONY_TCTX).format(name=self._row_text(current)))
            elif not page.steps:
                parts.append(_T("Stopped before any change", CEREMONY_TCTX))
            return " · ".join(parts)
        if self._mvp_in_line:
            # The heroes' bars gave way (a narrow, short stage): the MVP stays named.
            parts.append(_T("MVP {name}", CEREMONY_TCTX).format(name=page.mvp))
        return " · ".join(parts)

    @staticmethod
    def _row_text(row: ObjectiveRow) -> str:
        """The task list's text, or the phase word of a row made from a phase (as the tracker card says it)."""
        return (phase_word(row.phase) or row.text) if row.phase else row.text

    @staticmethod
    def _stats(page: Settlement) -> list[str]:
        """The run's numbers as the snapshot reports them: objectives done, time, works, steps."""
        items = [f"{page.done}/{page.total}"] if page.total else []
        if page.seconds > 0:
            items.append(clock_text(page.seconds))
        return items + [str(page.works), str(page.steps)]

    def _actions(self, page: Settlement) -> list[_Action]:
        session_id = page.session_id
        actions: list[_Action] = []
        if page.reason == "balance":
            # Genesis CP ran out: exchange them (the run goes on by itself); the user's own API key: its settings.
            if page.official:
                actions.append(_Action("exchange", _T("Exchange Genesis CP"), lambda: self._open_settings("account"),
                                       _T("Exchange Genesis CP in the account page; the task goes on by itself",
                                          CEREMONY_TCTX)))
            else:
                actions.append(_Action("services", _T("Models & Services"), lambda: self._open_settings("generation"),
                                       _T("Check your API service; the task goes on by itself", CEREMONY_TCTX)))
        if page.reason == "verify":
            actions.append(_Action("check", _T("Check again", CEREMONY_TCTX), lambda: self._check_again(page),
                                   _T("The Agent checks the result once more", CEREMONY_TCTX)))
        if page.stopped:
            actions.append(_Action("continue", _T("Finish the rest", CEREMONY_TCTX), lambda: self._finish_rest(page),
                                   _T("The Agent finishes the unfinished objectives", CEREMONY_TCTX)))
        if self._replayable and self.app.__dict__.get("agent_presence") is not None:
            actions.append(_Action("replay", _T("Replay", CEREMONY_TCTX), lambda: self._replay(session_id),
                                   _T("Play this task back step by step", CEREMONY_TCTX)))
        if page.stopped:
            actions.append(_Action("close", _T("Close", CEREMONY_TCTX), self.close_settlement))
            return actions
        film = self.app.__dict__.get("director_film")
        if self._replayable and film is not None:
            state, path, percent = film.film_for(session_id)
            if state == "done" and path is not None:
                # The saved video, right here: it plays in the system's player.
                actions.append(_Action("film_open", _T("Show video", CEREMONY_TCTX), lambda: film.open_film(path),
                                       _T("Play the saved replay", CEREMONY_TCTX)))
            elif state == "making":
                label = (_T("Saving replay…", CEREMONY_TCTX) if percent is None
                         else _T("Saving replay {percent}%", CEREMONY_TCTX).format(percent=percent))
                actions.append(_Action("film", label, lambda: None, enabled=False))
            else:
                actions.append(_Action("film", _T("Save replay", CEREMONY_TCTX), lambda: self._film(session_id),
                                       _T("Make a video from the replay", CEREMONY_TCTX)))
        camera = self.app.__dict__.get("camera_director")
        if camera is not None and (camera.can_go_home or (camera.directing and camera.shot is not None
                                                          and camera.shot.kind in {"reveal", "replay"})):
            actions.append(_Action("home", _T("Back to my view", CEREMONY_TCTX), self._home,
                                   _T("Return to the view from before the run", CEREMONY_TCTX)))
        return actions

    # Shared with the chat's result card ---------------------------------------------------------------------------
    def can_replay(self, settlement: Settlement) -> bool:
        """The settlement is this Blender session's latest task of its conversation and has changes to replay."""
        session_id = settlement.session_id
        return (not settlement.stopped and settlement.task >= 0 and JOURNAL.latest(session_id) == settlement.task
                and TaskReplay.replayable(session_id) > 0 and self.app.__dict__.get("agent_presence") is not None)

    def replay(self, session_id: str) -> None:
        self._replay(session_id)

    def film(self, session_id: str) -> None:
        """保存回放, or play the video once it is saved."""
        film = self.app.__dict__.get("director_film")
        if film is None:
            return
        state, path, _percent = film.film_for(session_id)
        if state == "done" and path is not None:
            film.open_film(path)
        elif state != "making":
            film.save_from_replay(session_id)

    def frame(self, name: str) -> None:
        self._frame(name)

    def loot_texture(self, name: str) -> int:
        """A work's picture from the latest settlement (0 while there is none)."""
        item = next((item for item in self._loot if item.name == name), None)
        return item.texture if item is not None else 0

    def _replay(self, session_id: str, index: int = -1) -> None:
        """Open the task's replay, from entry ``index`` when one is given."""
        presence = self.app.__dict__.get("agent_presence")
        if presence is None or not presence.start_replay(session_id):
            return
        self.close_settlement()
        replay = presence.replay
        if index >= len(replay.steps):
            replay.seek_end()
        elif index > 0:
            replay.seek(index)

    def _film(self, session_id: str) -> None:
        if self.app.director_film.save_from_replay(session_id):
            self.close_settlement()

    def _home(self) -> None:
        self.app.camera_director.back_to_my_view()
        self.close_settlement()

    def _open_settings(self, category: str) -> None:
        """The same page the chat's pause notice opens (账户 for Genesis CP, 模型与服务 for an API key)."""
        app = self.app

        def open_page(_context) -> None:
            app.settings_panel.open_unified(category)

        app.schedule_action(open_page)
        self.close_settlement()

    def _check_again(self, page: Settlement) -> None:
        """Ask the conversation to run its final check again."""
        service = self._service()
        if service is None or not service.queue_message(page.session_id, _T("Check the result again", CEREMONY_TCTX),
                                                         mode="followup"):
            self.app.push_info_message(_T("Cannot continue right now", CEREMONY_TCTX))
            return
        self.close_settlement()

    def finish_rest(self, settlement: Settlement) -> None:
        """The chat card's 继续完成."""
        self._finish_rest(settlement)

    def _finish_rest(self, page: Settlement) -> None:
        """Ask the same conversation to finish the rest; the runtime puts its unfinished task list in that turn."""
        service = self._service()
        if service is None or not service.queue_message(page.session_id, _T("Finish the remaining tasks", CEREMONY_TCTX),
                                                         mode="followup"):
            self.app.push_info_message(_T("Cannot continue right now", CEREMONY_TCTX))
            return
        self.close_settlement()

    def _frame(self, name: str) -> None:
        """A loot tile: select the object and frame it; the run's closing shot ends so it does not take the view back."""
        DIRECTOR.end_closing()

        def run(context: Context) -> None:
            obj = bpy.data.objects.get(name)
            if obj is None:
                return
            for other in context.selected_objects:
                other.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj
            self.app.scene_focus.request_focus()

        self.app.schedule_action(run)

    # The Simple level's pill -----------------------------------------------------------------------------------
    def _draw_pill(self, pill: Pill, now: float, unit: float, stage: _Rect, snapshot: dict) -> None:
        alpha = pill.alpha(now)
        label = _T("Task interrupted" if pill.stopped else "Task complete", CEREMONY_TCTX)
        label_px = font_px(ACTION, unit)
        height = 48 * unit
        view = _T("View results", CEREMONY_TCTX)
        button_w = scene_button_width(view, unit=unit, label_size=ACTION.px)
        label_w = self._width(label, label_px)
        width = 18 * unit + 14 * unit + label_w + 14 * unit + button_w + 8 * unit
        cx = (stage.x_min + stage.x_max) * .5
        x = cx - width * .5
        blocks = self._blocks(stage, (x, x + width))
        if pill.top is None or any(y0 < pill.top + height and y1 > pill.top for y0, y1 in blocks):
            # The highest free spot of the stage's centre column, clear of the bars at its top; it moves only when
            # a bar shows up under it later (the camera director's end bar).
            pill.top = first_gap(stage.y_min + 12 * unit, stage.y_max - 12 * unit, blocks, height + 16 * unit) + 8 * unit
        y = pill.top
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, max(.01, alpha))
        try:
            if imgui.begin("##TaskCeremonyPill", False, _FLAGS):
                self._publish()
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + width, y + height), theme=get_theme(), unit=unit,
                                    rounding=height * .5)
                dot = (x + 22 * unit, y + height * .5)
                # The window's style alpha fades everything drawn here.
                dl.add_circle_filled(dot, 6 * unit, _col(RED if pill.stopped else GOLD, 1.))
                self._text(dl, label, label_px, (dot[0] + 14 * unit, y + (height - label_px) * .5),
                           _col((1., 1., 1.), 1.))
                imgui.set_cursor_screen_pos((x + width - button_w - 8 * unit, y + 6 * unit))
                if scene_button("##ceremony-pill-view", view, size=(button_w, height - 12 * unit), unit=unit,
                                kind="tile", label_size=ACTION.px, primary=True):
                    self.open_settlement(pill.session_id, pill.key)
                self.control_rects["pill_view"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                if (mouse_hovering_rect((x, y), (x + width, y + height)) and not imgui.is_any_item_hovered()
                        and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
                    pill.closed = True
                self.control_rects["pill"] = ((x, y), (x + width, y + height))
            imgui.end()
        finally:
            imgui.pop_style_var(2)
        snapshot["pill"] = {"rect": (x, y, x + width, y + height), "alpha": round(alpha, 3), "key": pill.key}


def loot_roots_each(names: list[str]) -> list[str]:
    """Each name's top object (``loot_roots`` keeps each root once; this keeps one per name)."""
    return [loot_roots((name,), _parent_name)[0] for name in names]


def _parent_name(name: str) -> str:
    obj = bpy.data.objects.get(name)
    parent = obj.parent if obj is not None else None
    return parent.name if parent is not None else ""


__all__ = ["CeremonyOverlay"]
