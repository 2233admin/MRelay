"""The whole-task replay: a finished task played back in a temporary scene, one pointer per hero, with camera work.

The task journal (``agent/visibility/journal.py``) holds a task's entries in order. Their snapshots
hold what each step changed (``agent/tools/blender_scene/journal_hooks.py``).

The replay opens a temporary scene in the window, with the user's world and units, and fills it:
- the objects the task did not touch are linked from the user's scene, so they show as they are;
- each touched object is linked, read only, from the snapshot that shows it at the current step
  (``state_at``).
The user's scene and its undo history stay as they are.

Each step plays like a demo step, at 0.5x to 8x:
- the hero's pointer moves with its hand to where the step happened;
- at the click, the key caps or menu path show;
- then the step's change appears.
Generations and background builds play too: a placeholder box grows where the result will stand and shows its
progress, a background build scans through its box, and the asset appears where its box stood. The end-of-run tidy
brackets the groups it made, the lead's split sends each hero to its share, and a look shows a magnifier pulse where
the Agent looked.

An entry of the user's shows on the "you" lane. The replay bar (``gui/components/replay_timeline_bar.py``) holds the
controls, the task's chapters (接取 / 分析 / 分派 / 建造 / 生成 / 整理 / 完成; click to jump) and a lane per hero, the
user and the camera, with a playhead; clicking a lane shows only that hero's steps (the others' changes still apply
at once), clicking the track goes to that moment. The bar opens folded into one strip (progress, chapter, the step controls);
its chevron unfolds the lanes, its grip drags it (kept while Blender runs) and a double-click on the grip puts it back.
It stands on the stage clear of the chat and the side panels; unfolded it takes at most 68% of the stage's width and
62% of its height, the lanes shrinking to fit.

大师运镜 directs the replay: while it plays, the director reads the replay's own signals (``replay_timeline``,
through ``director.REPLAY_SOURCE``) as one demo run, so the demo camera setting and the user's takeover apply.
Closing puts the user's view back.

Closing puts the window back on the user's scene and removes the temporary scene and everything it
linked. A run of the Agent, a demo, or the scene going away (undo) closes the replay too. Scene
changes run on the host timer, never while drawing. The film (``gui/director_film.py``) plays a replay to export it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import cos, radians, sin
import os
from time import monotonic
from typing import TYPE_CHECKING

import bpy
from mathutils import Vector
from slimgui import imgui

from ..agent.roles.localization import active_locale
from ..agent.speaker_identity import display_speaker_name
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.visibility.actions import render as render_phrase, tool_card_phrase
from ..agent.visibility.demo import DEMO
from ..agent.visibility.director import DIRECTOR, REPLAY_SOURCE, Signals
from ..agent.visibility.journal import (JOURNAL, REPLAY_GUARD, SCENE_KINDS, USER_ACTOR, JournalStep, state_at,
                                        touched_names)
from ..agent.visibility.replay_timeline import (BAR_HEIGHT_SHARE, BAR_WIDTH_SHARE, CAMERA_LANE, Chapter, OpenBox,
                                                Timeline, chapter_at, chapters, fit_lanes, open_boxes, place_bar,
                                                replay_signals, step_objects, timeline)
from ..gui import agent_marks, guide_motion, hand_motion
from ..gui.app.style_scopes import push_shell_window
from ..gui.components.demo_bar import DemoBarFonts
from ..gui.components.demo_marks import (draw_drag_line, draw_key_caps, draw_mouse, draw_value_chip, key_caps_size,
                                         partial_value)
from ..gui.components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                          draw_guide_ripple, guide_chip_size)
from ..gui.components.replay_timeline_bar import (ReplayBarSpec, ReplayChapter, ReplayClip, ReplayLane,
                                                  draw_replay_bar, replay_bar_rows, replay_bar_size)
from ..gui.components.stage_bar import StageBarAction, StageBarLabels
from ..gui.scene_focus import ViewState, _apply, _view
from .demo_player import blender_label, hero_color
from .director_overlay import SHOT_WORDS
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...i18n.translations.camera_director import CONTEXT as DIRECTOR_TCTX
from ...logger import logger

if TYPE_CHECKING:
    from ..gui.app.themes.scheme import Color
    from ..panels.app import AIStudio
    from .demo_player import DemoPlayer


Rect = agent_marks.Rect
Point = agent_marks.Point
SPEEDS = (.5, 1., 2., 4., 8.)
SCENE_NAME = "InfHeartOS Replay"
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
# A step at 1x, in seconds: the hand thinks, moves and clicks; a drag runs; the change shows and holds.
_THINK = .12
_AFTER_CLICK = .45
_DRAG = .9
_HOLD = .8
# The user's entries show this long; a step without a place to point at shows its caption this long.
_USER = 1.4
_CAPTION = 1.
# Steps without a hand (at 1x): (the effect starts, the change shows, the step ends).
_BEATS = {"progress": (0., .3, .7), "landed": (.2, .8, 2.), "failed": (.1, .4, 1.2), "build": (.1, .4, 1.6),
          "observe": (.1, .2, 1.2), "tidy": (.15, .6, 1.8)}
# A box grows this long once it shows; a landed box fades this long.
_GROW = .7
_FADE = .5
_USER_COLOR = (.965, .796, .184, 1.)
_CAMERA_COLOR = (.62, .68, .78, 1.)
_SHOT_COLORS = {"act": (.98, .62, .29, 1.), "shot": (.96, .37, .45, 1.), "observe": (.45, .74, .98, 1.),
                "wait": (.69, .55, .98, 1.), "think": (.55, .58, .66, 1.)}
_FAILED = (.95, .36, .36, 1.)
_RIPPLE = .6
_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, KeyError, OSError)
# English sources of the chapter names (GUIDE context).
CHAPTER_WORDS = {"accept": "Take on", "analyse": "Analyse", "dispatch": "Assign", "build": "Build",
                 "generate": "Generate", "tidy": "Tidy up", "done": "Finish"}
BUILD_STATE_WORDS = {"writing": "Writing the script", "running": "Building", "draft": "Draft ready",
                     "checking": "Checking", "waiting": "Waiting for you"}


@dataclass(frozen=True)
class _Plan:
    """One entry's timeline at 1x from its start: the hand's strokes, its click, when the change shows, its end.
    ``hand`` is False for a step that plays as an effect where it happened (no pointer moves)."""

    index: int
    legs: tuple[guide_motion.Leg, ...]
    goal: Point | None
    end_point: Point | None
    cue: float
    apply: float
    end: float
    hand: bool = True


class TaskReplay:
    def __init__(self, app: AIStudio, player: DemoPlayer) -> None:
        self.app = app
        self.player = player
        self.control_rects: dict[str, tuple[Point, Point]] = {}
        self.debug_snapshot: dict = {}
        self.bar_rect: Rect | None = None
        self.session_id = ""
        self.steps: tuple[JournalStep, ...] = ()
        self.timeline: Timeline | None = None
        self.chapters: tuple[Chapter, ...] = ()
        self.index = 0
        self.clock = 0.
        self.speed = 1.
        self.paused = False
        self.ended = False
        # The film plays this replay to export it (``gui/director_film.py``): the bar only offers Close.
        self.filming = False
        # Only this hero's (actor's) steps play; "" plays everyone's.
        self.only = ""
        # The scene: what is applied (entries done) and wanted, the scenes, and what the replay linked.
        self.applied = -1
        self._wanted = -1
        self._scene = ""
        self._original = ""
        self._open = False
        self._closing = False
        self._libraries: dict[str, str] = {}
        self._shown: dict[str, str] = {}
        self._linked_objects: dict[str, bpy.types.Object] = {}
        self._context: list[str] = []
        # Each hero's pointer, where it rests; the current entry's plan; the last frame's time.
        self._pointers: dict[str, Point] = {}
        self._plan: _Plan | None = None
        self._last = 0.
        # The camera: the director run this replay is, when the current entry began, and the user's view before.
        self._run = ""
        self._run_open = False
        self._since = 0.
        self._view: ViewState | None = None
        # Per task: the actors in order and each entry's caption (the bar reads them every frame).
        self._actor_list: list[str] = []
        self._captions: dict[int, str] = {}
        # The bar: folded into one strip (each replay starts folded) and where the user dragged it from its place
        # (kept while Blender runs).
        self.collapsed = True
        self._offset: tuple[float, float] = (0., 0.)

    # ------------------------------------------------------------------ what can be replayed

    @property
    def active(self) -> bool:
        return self._open or bool(self.steps)

    @staticmethod
    def replayable(session_id: str) -> int:
        """How many changes the session's latest task holds (0: nothing to replay)."""
        if not session_id:
            return 0
        return sum(1 for step in JOURNAL.steps(session_id) if step.kind in SCENE_KINDS)

    def start(self, session_id: str) -> str:
        """Open the replay of the session's latest task; returns why it cannot ("" when it opened)."""
        if self.active:
            return ""
        service = self.app.agent_panel.service
        if service.any_running() or any(demo.status == "playing" for demo in DEMO.tracks()):
            return _T("Wait until the Agent is done, then replay", GUIDE_TCTX)
        steps = JOURNAL.steps(session_id)
        if not any(step.kind in SCENE_KINDS for step in steps):
            return _T("Nothing to replay yet", GUIDE_TCTX)
        for demo in DEMO.tracks():
            DEMO.close(demo.id)
        self.session_id, self.steps = session_id, steps
        self.timeline, self.chapters = timeline(steps), chapters(steps)
        self._actor_list, self._captions = [], {}
        self.index, self.clock, self.paused, self.ended, self.only = 0, 0., False, False, ""
        self.applied, self._wanted, self._plan, self._pointers = -1, 0, None, {}
        self._since = monotonic()
        self.collapsed = True
        self._schedule(self._open_scene)
        return ""

    # ------------------------------------------------------------------ the scene (host timer)

    def _schedule(self, callback: Callable[[], None]) -> None:
        def run() -> None:
            try:
                callback()
            except Exception:
                logger.exception("A replay callback failed")
            return None
        bpy.app.timers.register(run, first_interval=0.0)

    def _window(self) -> bpy.types.Window | None:
        try:
            return self.app.context.window
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _open_scene(self) -> None:
        window = self._window()
        if window is None or not self.steps:
            self._reset()
            return
        original = window.scene
        self._view = self._read_view()
        scene = bpy.data.scenes.new(SCENE_NAME)
        scene.world = original.world
        units, source = scene.unit_settings, original.unit_settings
        units.system, units.scale_length, units.length_unit = source.system, source.scale_length, source.length_unit
        touched = set(touched_names(self.steps))
        view_layer = window.view_layer
        context = []
        for obj in original.objects:
            # The rest of the user's scene shows as it is (what is hidden there stays hidden).
            if obj.name in touched or not obj.visible_get(view_layer=view_layer):
                continue
            scene.collection.objects.link(obj)
            context.append(obj.name)
        self._original, self._scene, self._context, self._open = original.name, scene.name, context, True
        window.scene = scene
        # The Agent's next scene tool or demo puts the user's scene back first.
        REPLAY_GUARD.set(self.close_now)
        self._sync(0)
        self._start_camera()

    def _replay_scene(self) -> bpy.types.Scene | None:
        return bpy.data.scenes.get(self._scene) if self._scene else None

    def _library(self, path: str) -> bpy.types.Library | None:
        """The snapshot linked as a library (once): all its objects, read only."""
        name = self._libraries.get(path)
        library = bpy.data.libraries.get(name) if name else None
        if library is not None:
            return library
        if not path or not os.path.exists(path):
            return None
        try:
            with bpy.data.libraries.load(path, link=True) as (data_from, data_to):
                data_to.objects = list(data_from.objects)
        except _ERRORS:
            logger.exception("A replay snapshot could not be linked")
            return None
        wanted = os.path.normcase(os.path.normpath(path))
        library = next((item for item in bpy.data.libraries
                        if os.path.normcase(os.path.normpath(bpy.path.abspath(item.filepath))) == wanted), None)
        if library is not None:
            self._libraries[path] = library.name
        return library

    def _linked(self, path: str, name: str) -> bpy.types.Object | None:
        library = self._library(path)
        if library is None:
            return None
        return next((obj for obj in bpy.data.objects if obj.library == library and obj.name == name), None)

    def _sync(self, position: int) -> None:
        """The scene as it was once the task's first ``position`` entries were done."""
        scene = self._replay_scene()
        if scene is None:
            return
        want = state_at(self.steps, position)
        for name, path in want.items():
            if self._shown.get(name, "") == path:
                continue
            old = self._shown.pop(name, "")
            self._linked_objects.pop(name, None)
            if old:
                linked = self._linked(old, name)
                if linked is not None and scene in linked.users_scene:
                    scene.collection.objects.unlink(linked)
            if path:
                linked = self._linked(path, name)
                if linked is not None:
                    scene.collection.objects.link(linked)
                    self._shown[name] = path
                    self._linked_objects[name] = linked
        self.applied = position
        # Snapshots nothing shows any more are let go; the next step's stays ready.
        upcoming = {self.steps[position].snapshot} if position < len(self.steps) else set()
        needed = set(self._shown.values()) | upcoming
        for path in [path for path in self._libraries if path not in needed]:
            library = bpy.data.libraries.get(self._libraries.pop(path))
            if library is not None:
                bpy.data.libraries.remove(library)
        if upcoming - {""}:
            self._library(next(iter(upcoming)))

    def close(self) -> None:
        """Back to the user's scene; the temporary scene and what it linked go (on the host timer)."""
        if not self.active or self._closing:
            return
        self._closing = True
        self._schedule(self.close_now)

    def close_now(self) -> None:
        """Back to the user's scene at once (main thread, outside drawing)."""
        self._stop_camera()
        try:
            window = self._window()
            scene = self._replay_scene()
            original = bpy.data.scenes.get(self._original) if self._original else None
            if window is not None and original is not None and (scene is None or window.scene == scene):
                window.scene = original
            if scene is not None:
                bpy.data.scenes.remove(scene)
            for name in self._libraries.values():
                library = bpy.data.libraries.get(name)
                if library is not None:
                    bpy.data.libraries.remove(library)
        except _ERRORS:
            logger.exception("The replay could not put the scene back")
        self._restore_view()
        self._reset()

    def _reset(self) -> None:
        REPLAY_GUARD.set(None)
        REPLAY_SOURCE.set(None)
        self.steps, self.session_id, self._open, self._closing = (), "", False, False
        self.timeline, self.chapters, self.filming = None, (), False
        self._scene, self._original, self._libraries, self._shown, self._context = "", "", {}, {}, []
        self._linked_objects, self._view, self._actor_list, self._captions = {}, None, [], {}
        self._plan, self._pointers, self.applied, self._wanted = None, {}, -1, -1
        self.control_rects, self.debug_snapshot, self.bar_rect = {}, {}, None

    def _alive(self) -> bool:
        """The temporary scene is still there (an undo may have taken it away)."""
        return not self._open or self._replay_scene() is not None

    # ------------------------------------------------------------------ the camera (大师运镜)

    def _read_view(self) -> ViewState | None:
        try:
            context = self.app.context
            return ViewState.read(_view(context), context.space_data)
        except _ERRORS:
            return None

    def _restore_view(self) -> None:
        """The view as the user had it before the replay (the director moved it)."""
        view, self._view = self._view, None
        if view is None:
            return
        try:
            context = self.app.context
            _apply(_view(context), view, camera=view.perspective == "CAMERA", space=context.space_data)
            if context.area is not None:
                context.area.tag_redraw()
        except _ERRORS:
            logger.debug("The replay could not put the view back", exc_info=True)

    def _start_camera(self) -> None:
        """The director takes the replay as one demo run and reads its signals."""
        self._run = "replay:" + self.session_id
        REPLAY_SOURCE.set(self.signals, self._object)
        DIRECTOR.run_started(self._run, monotonic(), demo=True)
        self._run_open = True

    def _end_camera_run(self) -> None:
        """The replay reached its end: the director closes with its reveal."""
        if self._run_open:
            self._run_open = False
            DIRECTOR.run_finished(self._run, monotonic())

    def _stop_camera(self) -> None:
        REPLAY_SOURCE.set(None)
        self._end_camera_run()
        if self._run:
            DIRECTOR.end_closing()
            camera = self.app.__dict__.get("camera_director")
            if camera is not None:
                camera.cancel()
        self._run = ""

    def _object(self, name: str) -> bpy.types.Object | None:
        """The object the replay shows under ``name`` (a snapshot's), for the camera."""
        obj = self._linked_objects.get(name)
        try:
            return obj if obj is not None and obj.name == name else None
        except ReferenceError:
            return None

    def signals(self, now: float) -> Signals:
        """What the director reads while the replay plays: the current entry as a live run would show it."""
        if not self.steps or self.applied < 0:
            return Signals(now)
        return replay_signals(self.steps, self.index, self._since, now, self.session_id,
                              playing=not self.ended, name=self._name, shown=self._shown_step)

    # ------------------------------------------------------------------ playing

    def _actors(self) -> list[str]:
        """The heroes in the order they first acted, then the user."""
        if not self._actor_list and self.steps:
            heroes = list(dict.fromkeys(step.actor for step in self.steps if step.kind != "user"))
            if any(step.kind == "user" for step in self.steps):
                heroes.append(USER_ACTOR)
            self._actor_list = heroes
        return self._actor_list

    def _color(self, actor: str) -> Color:
        if actor == USER_ACTOR:
            return _USER_COLOR
        if actor == CAMERA_LANE:
            return _CAMERA_COLOR
        heroes = [item for item in self._actors() if item != USER_ACTOR]
        return hero_color(heroes.index(actor) if actor in heroes else 0)

    def _speaker(self, actor: str) -> dict:
        mine = [step.speaker for step in self.steps if step.actor == actor and step.speaker]
        return next((speaker for speaker in mine if speaker.get("avatar")), mine[0] if mine else {})

    def _name(self, actor: str) -> str:
        if actor == USER_ACTOR:
            return _T("You", GUIDE_TCTX)
        if actor == CAMERA_LANE:
            return _T("Camera", GUIDE_TCTX)
        speaker = self._speaker(actor)
        if speaker.get("name"):
            return display_speaker_name(speaker, active_locale())
        island = self.app.__dict__.get("activity_island")
        name = island.actor_for(self.session_id)[0] if island is not None and self.session_id else ""
        return name or _T("Agent")

    def _avatar(self, actor: str) -> int:
        avatar = self._speaker(actor).get("avatar")
        return speaker_texture(avatar) if isinstance(avatar, str) and avatar else speaker_texture("")

    def caption(self, step: JournalStep) -> str:
        """What an entry did, in the user's language."""
        if step.kind == "generation":
            return {"shown": _T("Generate · {name}", GUIDE_TCTX),
                    "progress": _T("Generating {percent}%", GUIDE_TCTX),
                    "landed": _T("{name} landed", GUIDE_TCTX),
                    "failed": _T("Generation failed · {name}", GUIDE_TCTX)}.get(
                step.action, "{name}").format(name=step.caption, percent=int(max(0., step.progress) * 100))
        if step.kind == "build":
            if step.action == "progress":
                word = BUILD_STATE_WORDS.get(step.value, "")
                return _T(word, GUIDE_TCTX) if word else step.caption
            return {"shown": _T("Background build · {name}", GUIDE_TCTX),
                    "landed": _T("Built · {name}", GUIDE_TCTX),
                    "failed": _T("Build failed · {name}", GUIDE_TCTX)}.get(step.action, "{name}").format(
                name=step.caption)
        if step.kind == "dispatch":
            if step.action == "analyse":
                text = _T("Analyse the scene and split the work", GUIDE_TCTX)
                return f"{text} · {step.caption}" if step.caption else text
            return _T("Assigned · {share}", GUIDE_TCTX).format(share=step.caption) if step.caption else _T(
                "Assigned", GUIDE_TCTX)
        if step.kind == "tidy":
            count = len(step.objects)
            if step.action == "origin":
                return _T("Origins brought home · {count}", GUIDE_TCTX).format(count=count)
            return _T("Grouped · {count}", GUIDE_TCTX).format(count=count)
        if step.kind == "observe":
            if step.action == "screenshot":
                return _T("Screenshot", GUIDE_TCTX)
            names = "、".join(step.subjects[:3])
            return _T("Looked at {names}", GUIDE_TCTX).format(names=names) if names else _T("Looked", GUIDE_TCTX)
        if step.caption:
            return step.caption
        if step.kind == "tool":
            return render_phrase(tool_card_phrase(step.action, step.arguments, ""), _T)
        return step.action

    def _caption_of(self, index: int) -> str:
        text = self._captions.get(index)
        if text is None:
            text = self._captions[index] = self.caption(self.steps[index])
        return text

    def _shown_step(self, step: JournalStep) -> bool:
        return not self.only or step.actor == self.only

    @staticmethod
    def _handless(step: JournalStep) -> str:
        """The effect a step plays as instead of a hand ("" for a hand step)."""
        if step.kind in {"observe", "tidy"}:
            return step.kind
        if step.kind in {"generation", "build"}:
            if step.action == "shown":
                return "build" if step.kind == "build" else ""
            return step.action
        return ""

    def _plan_for(self, index: int, unit: float, reduced: bool, safe: Rect) -> _Plan:
        step = self.steps[index]
        if step.kind == "user":
            return _Plan(index, (), None, None, 0., _USER * .5, _USER)
        outside = (-1e9, -1e9)
        goal = self.player.screen_point(step.target, outside) if step.target is not None else outside
        effect = self._handless(step)
        if effect:
            cue, apply, end = _BEATS[effect]
            return _Plan(index, (), None if goal == outside else goal, None, cue, apply, end, hand=False)
        if goal == outside:
            return _Plan(index, (), None, None, 0., _CAPTION * .5, _CAPTION)
        end_point = self.player.screen_point(step.end, outside) if step.drag and step.end is not None else outside
        end_point = None if end_point == outside else end_point
        origin = self._pointers.get(step.actor) or (safe[0] + safe[2] * .78, safe[1] + safe[3] * .22)
        if reduced:
            legs, cue = (), _THINK
        else:
            feel = hand_motion.hand_feel(str(step.speaker.get("role_id") or ""), step.actor)
            move = hand_motion.plan_move(origin, goal, feel, ("replay", self.session_id, step.index), start=_THINK,
                                         size=24. if step.drag else 40., unit=unit,
                                         avoid=tuple(point for actor, point in self._pointers.items()
                                                     if actor != step.actor))
            legs, cue = move.legs, max(move.ready, _THINK)
        apply = cue + (_DRAG if end_point is not None else _AFTER_CLICK)
        return _Plan(index, legs, goal, end_point, cue, apply, apply + _HOLD)

    def _go(self, index: int) -> None:
        self.index, self.clock, self._plan, self._since = index, 0., None, monotonic()

    def _advance(self, now: float, unit: float, reduced: bool, safe: Rect) -> None:
        """Move the replay's clock and go through the entries; the scene follows on the host timer."""
        dt = max(0., min(.25, now - self._last)) if self._last else 0.
        self._last = now
        if self.ended or self.applied < 0:
            return
        if self.only and not self._shown_step(self.steps[self.index]):
            # Another hero's steps apply at once while only one hero is shown.
            following = next((index for index in range(self.index, len(self.steps))
                              if self._shown_step(self.steps[index])), len(self.steps))
            self._wanted = following
            self._schedule(lambda: self._sync(following))
            if following >= len(self.steps):
                self.index, self.ended, self.paused = len(self.steps) - 1, True, True
                self._end_camera_run()
                return
            self._go(following)
        if self._plan is None or self._plan.index != self.index:
            self._plan = self._plan_for(self.index, unit, reduced, safe)
        if not self.paused:
            self.clock += dt * self.speed
        plan = self._plan
        if self.clock >= plan.apply and self._wanted < self.index + 1:
            self._wanted = self.index + 1
            position = self.index + 1
            self._schedule(lambda: self._sync(position))
        if self.clock >= plan.end and self.applied >= self.index + 1:
            step = self.steps[self.index]
            if plan.goal is not None and plan.hand:
                self._pointers[step.actor] = plan.end_point or plan.goal
            if self.index + 1 >= len(self.steps):
                self.ended, self.paused = True, True
                self._end_camera_run()
                return
            self._go(self.index + 1)

    def seek(self, index: int) -> None:
        """Go to an entry, with the scene as it was just before it."""
        if not self.steps:
            return
        index = max(0, min(len(self.steps) - 1, index))
        if self.ended and self._run and not self._run_open:
            # Back into the task after its end: the camera directs again.
            DIRECTOR.run_started(self._run, monotonic(), demo=True)
            self._run_open = True
        self._go(index)
        self.ended = False
        self._wanted = index
        self._schedule(lambda: self._sync(index))

    def seek_end(self) -> None:
        """Straight to the end of the task."""
        if not self.steps:
            return
        self.seek(len(self.steps) - 1)
        self.clock = 1e6

    def _answer(self, action: StageBarAction, row: str, chapter: str, time: float) -> None:
        if action is StageBarAction.CLOSE:
            self.close()
        elif action is StageBarAction.TOGGLE:
            self.collapsed = not self.collapsed
        elif action in {StageBarAction.PAUSE, StageBarAction.PLAY}:
            self.paused = action is StageBarAction.PAUSE
        elif action is StageBarAction.SPEED:
            index = SPEEDS.index(self.speed) if self.speed in SPEEDS else 1
            self.speed = SPEEDS[(index + 1) % len(SPEEDS)]
        elif action is StageBarAction.BACK:
            self.seek(self.index - 1 if self.clock < .3 or self.ended else self.index)
            self.paused = False
        elif action is StageBarAction.FORWARD:
            if self.index + 1 < len(self.steps):
                self.seek(self.index + 1)
            else:
                self.seek_end()
        elif action is StageBarAction.AGAIN:
            self._pointers = {}
            self.seek(0)
            self.paused = False
        elif action is StageBarAction.SEEK and chapter:
            target = next((item.index for item in self.chapters if item.key == chapter), 0)
            if target >= len(self.steps):
                self.seek_end()
            else:
                self.seek(target)
                self.paused = False
        elif action is StageBarAction.SEEK and time >= 0 and self.timeline is not None:
            self.seek(self.timeline.index_at(time))
        elif action is StageBarAction.ROW and row and row != CAMERA_LANE:
            self.only = "" if self.only == row else row
            mine = [index for index, step in enumerate(self.steps) if step.actor == self.only]
            if self.only and mine and (self.ended or not any(index >= self.index for index in mine)):
                # That hero's steps are all behind: go back to its first one.
                self.seek(mine[0])
                self.paused = False
            self._plan = None

    # ------------------------------------------------------------------ drawing

    def draw(self, now: float, unit: float, reduced: bool, safe: Rect, dl: imgui.DrawList,
             top: float | None = None) -> bool:
        """Draw the replay; returns whether it is on screen. Its bar sits at ``top`` (under Studio's header),
        so the scene in the middle stays in view."""
        self.control_rects = {}
        if not self.active:
            return False
        if not self._alive() or self.app.agent_panel.service.any_running():
            # Undo took the temporary scene away, or the Agent started working: the user's scene comes back.
            self.close()
            return True
        if self.applied < 0:
            return True
        self._advance(now, unit, reduced, safe)
        plan = self._plan
        current = self.steps[self.index] if self.steps else None
        font = self.app.font_manager.bold_font
        boxes = self._draw_boxes(current, plan, now, unit, reduced, dl)
        for actor, point in self._pointers.items():
            if current is not None and actor == current.actor and plan is not None and plan.goal is not None and \
                    plan.hand and not self.ended:
                continue
            drift = (0., 0.) if reduced else hand_motion.drift(hand_motion.STEADY, now, ("replay", actor), unit)
            draw_guide_pointer(dl, (point[0] + drift[0], point[1] + drift[1]),
                               GuidePointerSpec(color=self._color(actor), avatar=self._avatar(actor)), font=font,
                               unit=unit)
        snapshot = {}
        if current is not None and plan is not None and not self.ended:
            if plan.hand:
                snapshot = self._draw_step(current, plan, now, unit, reduced, safe, dl)
            else:
                snapshot = self._draw_effect(current, plan, now, unit, reduced, safe, dl)
        self._draw_bar(unit, safe, safe[1] + 8. * unit if top is None else top)
        camera = self.app.__dict__.get("camera_director")
        shot = camera.shot if camera is not None else None
        self.debug_snapshot = dict(snapshot, index=self.index, count=len(self.steps), applied=self.applied,
                                   ended=self.ended, paused=self.paused, speed=self.speed, only=self.only,
                                   scene=self._scene, shown=dict(self._shown), context=len(self._context),
                                   libraries=len(self._libraries), pointers=dict(self._pointers),
                                   chapter=chapter_at(self.chapters, self.index, self.ended),
                                   chapters=[item.key for item in self.chapters], boxes=boxes,
                                   kind=current.kind if current is not None else "",
                                   action=current.action if current is not None else "",
                                   playhead=round(self._playhead(), 2), filming=self.filming,
                                   collapsed=self.collapsed, rect=self.bar_rect, offset=self._offset,
                                   camera=dict(shot=shot.kind if shot is not None else "",
                                               directing=bool(camera is not None and camera.directing)))
        return True

    # Boxes: generations and background builds standing in the replay ---------------------------------------------

    def _box_corners(self, target: tuple[float, float, float], box: tuple[float, ...], turn: float,
                     grow: float = 1.) -> list[Point] | None:
        """The box's eight corners on screen (bottom four first), or None when it is behind the view."""
        width, depth, height = (tuple(box) + (1., 1., 1.))[:3]
        width, depth, height = width * grow, depth * grow, height * grow
        angle = radians(turn)
        c, s = cos(angle), sin(angle)
        outside = (-1e9, -1e9)
        corners: list[Point] = []
        for z in (0., height):
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                x, y = sx * width * .5, sy * depth * .5
                point = self.player.screen_point((target[0] + x * c - y * s, target[1] + x * s + y * c,
                                                  target[2] + z), outside)
                if point == outside:
                    return None
                corners.append(point)
        return corners

    @staticmethod
    def _draw_box_edges(dl: imgui.DrawList, corners: list[Point], color: Color, alpha: float, unit: float) -> None:
        ink = imgui.get_color_u32((color[0], color[1], color[2], color[3] * alpha))
        thickness = max(1., 1.6 * unit)
        for ring in (0, 4):
            for edge in range(4):
                dl.add_line(corners[ring + edge], corners[ring + (edge + 1) % 4], ink, thickness)
        for edge in range(4):
            dl.add_line(corners[edge], corners[edge + 4], ink, thickness)
        top = corners[4:]
        dl.add_quad_filled(*top, imgui.get_color_u32((color[0], color[1], color[2], .08 * alpha)))

    def _draw_box(self, item: OpenBox, grow: float, now: float, unit: float, reduced: bool, dl: imgui.DrawList,
                  alpha: float = 1.) -> dict | None:
        corners = self._box_corners(item.target, item.box, item.turn, grow)
        if corners is None:
            return None
        color = self._color(item.actor)
        self._draw_box_edges(dl, corners, color, alpha, unit)
        if item.kind == "build" and not reduced:
            # The build effect: a glowing plane scans up through the box, again and again.
            phase = (now * .6) % 1.
            level = [(corners[index][0] + (corners[index + 4][0] - corners[index][0]) * phase,
                      corners[index][1] + (corners[index + 4][1] - corners[index][1]) * phase) for index in range(4)]
            dl.add_quad_filled(*level, imgui.get_color_u32((color[0], color[1], color[2], .22 * alpha)))
            for edge in range(4):
                dl.add_line(level[edge], level[(edge + 1) % 4],
                            imgui.get_color_u32((color[0], color[1], color[2], .9 * alpha)), max(1., 2. * unit))
        if grow >= .99:
            font = self.app.font_manager.bold_font
            if item.kind == "build":
                word = BUILD_STATE_WORDS.get(item.status, "")
                text = f"{item.name} · {_T(word, GUIDE_TCTX)}" if word else _T(
                    "Background build · {name}", GUIDE_TCTX).format(name=item.name)
            else:
                text = f"{item.name} · " + _T("Generating {percent}%", GUIDE_TCTX).format(
                    percent=int(item.progress * 100))
            chip = GuideChipSpec(text, color=color)
            width, height = guide_chip_size(chip, font, unit)
            top = min(point[1] for point in corners[4:])
            centre = sum(point[0] for point in corners[4:]) * .25
            draw_guide_chip(dl, (centre - width * .5, top - height - 8. * unit, width, height), chip, font=font,
                            unit=unit, alpha=alpha)
        return dict(ref=item.ref, kind=item.kind, progress=round(item.progress, 2), grow=round(grow, 2))

    def _draw_boxes(self, current: JournalStep | None, plan: _Plan | None, now: float, unit: float, reduced: bool,
                    dl: imgui.DrawList) -> list[dict]:
        """Every placeholder standing now: those shown earlier, the current one growing once it shows."""
        if not self.steps:
            return []
        applied = current is not None and plan is not None and plan.index == self.index and self.clock >= plan.apply
        position = len(self.steps) if self.ended else self.index + (1 if applied else 0)
        drawn = []
        for item in open_boxes(self.steps, position):
            grow = 1.
            if current is not None and item.shown == self.index and plan is not None and not self.ended:
                grow = 1. if reduced else max(.02, min(1., (self.clock - plan.apply) / _GROW))
                grow = guide_motion.minimum_jerk(grow)
            if self.only and item.actor != self.only:
                continue
            info = self._draw_box(item, grow, now, unit, reduced, dl)
            if info is not None:
                drawn.append(info)
        return drawn

    # Steps without a hand -------------------------------------------------------------------------------------------

    def _object_screen_rect(self, names: tuple[str, ...]) -> Rect | None:
        """The screen rectangle around what the replay shows of ``names`` (and their children)."""
        outside = (-1e9, -1e9)
        xs: list[float] = []
        ys: list[float] = []
        # A group's parts are kept in other snapshots than the group: find them by name in the user's scene.
        wanted = list(dict.fromkeys(names[:32]))
        for name in names[:32]:
            local = bpy.data.objects.get(name)
            if local is not None:
                wanted.extend(child.name for child in local.children_recursive[:96])
        objects = [obj for obj in (self._object(name) or bpy.data.objects.get(name)
                                   for name in dict.fromkeys(wanted)) if obj is not None]
        for obj in objects[:128]:
            try:
                matrix = obj.matrix_world
                corners = [matrix @ Vector(corner) for corner in obj.bound_box]
            except _ERRORS:
                continue
            for corner in corners:
                point = self.player.screen_point(tuple(corner), outside)
                if point != outside:
                    xs.append(point[0])
                    ys.append(point[1])
        if not xs:
            return None
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

    def _draw_effect(self, step: JournalStep, plan: _Plan, now: float, unit: float, reduced: bool, safe: Rect,
                     dl: imgui.DrawList) -> dict:
        """A step that plays where it happened: a landing, a build appearing, a look, a tidy."""
        if not self._shown_step(step):
            return {}
        font = self.app.font_manager.bold_font
        clock = self.clock
        color = _FAILED if not step.ok else self._color(step.actor)
        effect = self._handless(step)
        text = self.caption(step)
        anchor = plan.goal
        if effect in {"landed", "failed"} and step.target is not None:
            item = OpenBox(step.ref, step.kind, step.actor, self.index, step.target, step.box or (1., 1., 1.),
                           step.turn, 1., "", "", step.caption)
            if clock < plan.apply:
                # The box fills up, then the asset takes its place.
                self._draw_box(item, 1., now, unit, reduced, dl, alpha=1.)
            elif clock < plan.apply + _FADE:
                corners = self._box_corners(item.target, item.box, item.turn)
                if corners is not None:
                    fade = 1. - (clock - plan.apply) / _FADE
                    self._draw_box_edges(dl, corners, color, fade, unit)
        elif effect == "tidy":
            rect = self._object_screen_rect(step.objects)
            if rect is not None and clock >= plan.cue:
                self._draw_brackets(dl, rect, color, min(1., (clock - plan.cue) / .3), unit)
                anchor = (rect[0] + rect[2] * .5, rect[1])
        elif effect == "observe" and anchor is not None and clock >= plan.cue:
            self._draw_magnifier(dl, anchor, clock - plan.cue, color, unit, reduced)
        if effect == "progress":
            return dict(effect=effect, caption=text, actor=step.actor)
        chip = GuideChipSpec(text, color=color)
        width, height = guide_chip_size(chip, font, unit)
        if anchor is None:
            bar = self.bar_rect or (safe[0], safe[1], safe[2], 40. * unit)
            rect = (bar[0] + (bar[2] - width) * .5, bar[1] + bar[3] + 10. * unit, width, height)
        else:
            rect = (max(safe[0] + 8. * unit, min(anchor[0] - width * .5, safe[0] + safe[2] - width - 8. * unit)),
                    anchor[1] - height - 26. * unit, width, height)
        draw_guide_chip(dl, rect, chip, font=font, unit=unit)
        return dict(effect=effect, caption=text, actor=step.actor, goal=anchor,
                    beats=(round(plan.cue, 2), round(plan.apply, 2), round(plan.end, 2)), clock=round(clock, 2))

    @staticmethod
    def _draw_brackets(dl: imgui.DrawList, rect: Rect, color: Color, alpha: float, unit: float) -> None:
        """Corner brackets around a group, as the selection's group box shows it."""
        pad = 8. * unit
        x1, y1, x2, y2 = rect[0] - pad, rect[1] - pad, rect[0] + rect[2] + pad, rect[1] + rect[3] + pad
        arm = max(10. * unit, min(28. * unit, (x2 - x1) * .2, (y2 - y1) * .2))
        ink = imgui.get_color_u32((color[0], color[1], color[2], color[3] * alpha))
        thickness = max(1.5, 2.5 * unit)
        for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x2, y2, -1, -1), (x1, y2, 1, -1)):
            dl.add_line((x, y), (x + dx * arm, y), ink, thickness)
            dl.add_line((x, y), (x, y + dy * arm), ink, thickness)

    @staticmethod
    def _draw_magnifier(dl: imgui.DrawList, point: Point, elapsed: float, color: Color, unit: float,
                        reduced: bool) -> None:
        """Where the Agent looked: a magnifier with a pulse ring."""
        lens = 15. * unit
        centre = (point[0] - lens * .35, point[1] - lens * .35)
        if not reduced:
            for offset in (0., .35):
                phase = ((elapsed + offset) % .9) / .9
                ring = imgui.get_color_u32((color[0], color[1], color[2], .55 * (1. - phase)))
                dl.add_circle(centre, lens * (1. + phase * 1.6), ring, 0, max(1., 2. * unit))
        dl.add_circle_filled(centre, lens, imgui.get_color_u32((.07, .075, .09, .72)), 0)
        dl.add_circle(centre, lens, imgui.get_color_u32(color), 0, max(1.5, 3. * unit))
        handle = (centre[0] + lens * .72, centre[1] + lens * .72)
        dl.add_line(handle, (handle[0] + lens * .8, handle[1] + lens * .8), imgui.get_color_u32(color),
                    max(2., 4.5 * unit))
        dl.add_circle(centre, lens * .55, imgui.get_color_u32((1., 1., 1., .35)), 0, max(1., 1.2 * unit))

    def _draw_step(self, step: JournalStep, plan: _Plan, now: float, unit: float, reduced: bool, safe: Rect,
                   dl: imgui.DrawList) -> dict:
        font = self.app.font_manager.bold_font
        clock = self.clock
        if step.kind == "user" or plan.goal is None:
            if not self._shown_step(step):
                return {}
            text = (_T("You · {text}", GUIDE_TCTX).format(text=self.caption(step)) if step.kind == "user"
                    else self.caption(step))
            spec = GuideChipSpec(text, color=self._color(step.actor))
            width, height = guide_chip_size(spec, font, unit)
            bar = self.bar_rect or (safe[0], safe[1], safe[2], 40. * unit)
            draw_guide_chip(dl, (bar[0] + (bar[2] - width) * .5, bar[1] + bar[3] + 10. * unit, width, height), spec,
                            font=font, unit=unit)
            return dict(caption=text, actor=step.actor)
        color = self._color(step.actor)
        pointer = guide_motion.path_point(plan.legs, clock) or plan.goal
        if plan.end_point is not None and clock >= plan.cue:
            progress = max(0., min(1., (clock - plan.cue) / _DRAG))
            head = hand_motion.drag_point(plan.goal, plan.end_point, progress, ("replay", step.index), unit)
            draw_drag_line(dl, plan.goal, plan.end_point, progress, unit=unit, color=color, head=head)
            pointer = head
            if step.value:
                eased = guide_motion.minimum_jerk(guide_motion.skew(progress, .42))
                draw_value_chip(dl, (pointer[0], pointer[1] + 34. * unit), partial_value(step.value, eased),
                                font=font, unit=unit, color=color)
            if progress < 1.:
                draw_mouse(dl, (pointer[0] - 20. * unit, pointer[1] + 2. * unit), unit=unit, color=color)
        elif clock >= plan.cue:
            draw_guide_ripple(dl, plan.goal, agent_marks.ripple(plan.cue, clock, duration=_RIPPLE, reduced=reduced),
                              unit=unit, color=color)
        caps = key_caps_size(step.keys, font, unit) if clock >= plan.cue else (0., 0.)
        path = " › ".join(blender_label(word) for word in step.path)
        label = path or self.caption(step)
        chip = GuideChipSpec(label, color=color)
        chip_size = guide_chip_size(chip, font, unit)
        top = pointer[1] - chip_size[1] - 18. * unit - (caps[1] + 6. * unit if caps[1] else 0.)
        left = max(safe[0] + 8. * unit, min(pointer[0] + 14. * unit, safe[0] + safe[2] - chip_size[0] - 8. * unit))
        if caps[1]:
            draw_key_caps(dl, (left, top), step.keys, font=font, unit=unit)
        draw_guide_chip(dl, (left, top + (caps[1] + 6. * unit if caps[1] else 0.), *chip_size), chip, font=font,
                        unit=unit)
        trail = guide_motion.path_trail(plan.legs, clock, unit) if plan.legs else ()
        draw_guide_pointer(dl, pointer, GuidePointerSpec(color=color, avatar=self._avatar(step.actor)), font=font,
                           unit=unit, trail=trail)
        return dict(caption=self.caption(step), actor=step.actor, pointer=pointer, goal=plan.goal,
                    beats=(round(plan.cue, 2), round(plan.apply, 2), round(plan.end, 2)), clock=round(clock, 2))

    # The bar --------------------------------------------------------------------------------------------------------

    def _playhead(self) -> float:
        line = self.timeline
        if line is None:
            return 0.
        if self.ended:
            return line.total
        plan = self._plan
        fraction = self.clock / plan.end if plan is not None and plan.end > 0 else 0.
        return line.at(self.index, fraction)

    def _bar_spec(self) -> ReplayBarSpec:
        count = len(self.steps)
        if self.filming:
            title = _T("Filming the replay · {index}/{count}", GUIDE_TCTX).format(index=min(count, self.index + 1),
                                                                                 count=count)
        elif self.ended:
            title = _T("Replay done · {count} steps", GUIDE_TCTX).format(count=count)
        else:
            title = _T("Replay · {index}/{count}", GUIDE_TCTX).format(index=self.index + 1, count=count)
        labels = StageBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Speed", GUIDE_TCTX), "",
                                _T("Stop", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                                _T("Show only these steps; click again for everyone", GUIDE_TCTX),
                                back=_T("Previous step", GUIDE_TCTX), forward=_T("Next step", GUIDE_TCTX),
                                again=_T("Play again", GUIDE_TCTX), expand=_T("Show the details", GUIDE_TCTX),
                                collapse=_T("Collapse", GUIDE_TCTX))
        current_chapter = chapter_at(self.chapters, self.index, self.ended)
        passed = True
        items = []
        for chapter in self.chapters:
            if chapter.key == current_chapter:
                state, passed = "current", False
            else:
                state = "done" if passed else "ahead"
            items.append(ReplayChapter(chapter.key, _T(CHAPTER_WORDS[chapter.key], GUIDE_TCTX), state))
        current = self.steps[self.index] if self.steps and not self.ended else None
        line = self.timeline
        lanes = []
        for key in line.lanes if line is not None else ():
            tip = "" if key == CAMERA_LANE else _T("Show only these steps; click again for everyone", GUIDE_TCTX)
            lanes.append(ReplayLane(key, self._name(key), self._color(key),
                                    self._avatar(key) if key not in {USER_ACTOR, CAMERA_LANE} else 0,
                                    dim=bool(self.only) and key not in {self.only, CAMERA_LANE},
                                    current=current is not None and current.actor == key, tip=tip))
        clips = []
        playhead = self._playhead()
        for clip in line.clips if line is not None else ():
            if clip.lane == CAMERA_LANE:
                word = _T(SHOT_WORDS.get(clip.shot, "Think"), DIRECTOR_TCTX)
                clips.append(ReplayClip(clip.lane, clip.start, clip.end, _SHOT_COLORS.get(clip.shot, _CAMERA_COLOR),
                                        current=not self.ended and clip.start <= playhead < clip.end, tip=word))
                continue
            step = self.steps[clip.index]
            color = _FAILED if not step.ok else self._color(clip.lane)
            clips.append(ReplayClip(clip.lane, clip.start, clip.end, color, hatched=clip.hatched,
                                    current=not clip.hatched and clip.index == self.index and not self.ended,
                                    dim=not self._shown_step(step), tip=self._caption_of(clip.index)))
        detail = " · ".join(part for part in (
            _T(CHAPTER_WORDS[current_chapter], GUIDE_TCTX) if current_chapter in CHAPTER_WORDS else "",
            self._name(current.actor) if current is not None and current.actor else "") if part)
        return ReplayBarSpec(title, labels, tuple(items), tuple(lanes), tuple(clips),
                             line.total if line is not None else 0., playhead, paused=self.paused,
                             speed=format(self.speed, "g") + "x", ended=self.ended, recording=self.filming,
                             collapsed=self.collapsed, detail=detail,
                             grip_tip=_T("Drag to move; double-click to put it back in the middle", GUIDE_TCTX))

    def recenter(self) -> None:
        """Put the bar back in its place (the grip's double-click)."""
        self._offset = (0., 0.)

    def _stage(self, safe: Rect, top: float) -> Rect:
        """The part of the 3D view the bar may stand on: under ``top``, clear of the chat panel on the left and the
        panels on the right."""
        left, right = safe[0], safe[0] + safe[2]
        app = self.app.__dict__
        shell = app.get("studio_shell")
        if shell is not None and shell.win_rect[2] > 0:
            left = max(left, shell.win_rect[0] + shell.win_rect[2])
        history = app.get("history_panel")
        sidebar = app.get("sidebar_panel")
        rights = [history.window_rect if history is not None and history.visible else None,
                  sidebar.win_rect if sidebar is not None else None]
        for bounds in rights:
            if bounds and bounds[2] > 0 and bounds[0] > left:
                right = min(right, bounds[0])
        if right - left < safe[2] * .4:
            left, right = safe[0], safe[0] + safe[2]
        bottom = safe[1] + safe[3]
        return left, top, right - left, max(1., bottom - top)

    def _draw_bar(self, unit: float, safe: Rect, top: float) -> None:
        spec = self._bar_spec()
        fonts = DemoBarFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        stage = self._stage(safe, top)
        margin = 12. * unit
        room = (stage[0] + margin, stage[1], max(1., stage[2] - margin * 2), max(1., stage[3] - margin))
        width, height = replay_bar_size(spec, fonts, unit=unit)
        if self.collapsed:
            # Its content plus room for the chapter and hero, about the unfolded share: it can move sideways.
            wanted = max(width + 140. * unit, min(620. * unit, room[2] * BAR_WIDTH_SHARE))
            width = min(room[2], max(width, min(wanted, room[2] * .85)))
        else:
            # At most the share of the stage, never narrower than its own head and chapters.
            width = min(room[2], max(width, min(max(width, 760. * unit), room[2] * BAR_WIDTH_SHARE)))
            limit = room[3] * BAR_HEIGHT_SHARE
            if height > limit and spec.lanes:
                fixed, lane = replay_bar_rows(spec)
                spec = replace(spec, lane=fit_lanes(fixed, len(spec.lanes), lane, limit / unit))
                height = replay_bar_size(spec, fonts, unit=unit)[1]
        left, top, self._offset = place_bar(room, top, (width, height), self._offset)
        self.bar_rect = (left, top, width, height)
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height + 12. * unit), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            ident = "##AgentReplay"
            if imgui.begin(ident, False, _FLAGS):
                imgui.set_cursor_screen_pos((left, top))
                result = draw_replay_bar(ident, spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["replay:" + key] = ((x, y), (x + w, y + h))
                if result.recenter:
                    self.recenter()
                elif result.drag != (0., 0.):
                    self._offset = (self._offset[0] + result.drag[0], self._offset[1] + result.drag[1])
                if not self.filming or result.action in {StageBarAction.CLOSE, StageBarAction.TOGGLE}:
                    # While the film plays the replay, only Close and the fold answer.
                    self._answer(result.action, result.row, result.chapter, result.time)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()


__all__ = ["BUILD_STATE_WORDS", "CHAPTER_WORDS", "SCENE_NAME", "SPEEDS", "TaskReplay"]
