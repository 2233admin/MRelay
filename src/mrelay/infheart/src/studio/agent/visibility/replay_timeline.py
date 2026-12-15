"""The whole-task replay's chapters, multi-lane timeline and camera signals, from a task's journal entries.

* Chapters (``chapters``): 接取 / 分析 / 分派 / 建造 / 生成 / 整理 / 完成, each where its first entry is (only those the
  task has). "accept" is the start, "done" the end.
* Timeline (``timeline``): one lane per hero in the order heroes first acted, then the user's, then the camera's,
  like a video editor. Each entry is a clip as long as it plays at 1x (``step_seconds``); a generation or a
  background build also spans, hatched, from its placeholder to where it landed or failed. The camera lane holds the
  shot each entry asks for (``camera_kind``), merged while it stays the same.
* Open boxes (``open_boxes``): the placeholders standing at a point of the replay, with their latest progress.
* Signals (``replay_signals``): what the camera director (``director.py``) would read live at an entry, so 大师运镜
  directs the replay too. Each hero gets its own signal session, so shots and lanes name the right hero.

Pure Python: nothing here touches Blender.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .director import MarkSignal, Signals, TrackSignal, WaitSignal
from .journal import SCENE_KINDS, USER_ACTOR, JournalStep

CHAPTERS = ("accept", "analyse", "dispatch", "build", "generate", "tidy", "done")
CAMERA_LANE = "camera"
# An entry's length at 1x on the timeline (seconds), by what it is.
_SECONDS = {"user": 1.4, "observe": 1.2, "dispatch": 1.4, "shown": 1.6, "progress": .7, "landed": 2.,
            "failed": 1.2, "change": 2.}
# Ids of the replay's own presence signals start here (no live mark is that high while a replay plays).
SIGNAL_BASE = 1 << 30


@dataclass(frozen=True)
class Chapter:
    key: str
    # The entry it starts at; "done" is the number of entries (the end).
    index: int


def chapters(steps: tuple[JournalStep, ...]) -> tuple[Chapter, ...]:
    """The task's chapters in order, each at its first entry."""
    found: dict[str, int] = {"accept": 0}
    first_change = next((index for index, step in enumerate(steps) if step.kind in SCENE_KINDS), len(steps))
    for index, step in enumerate(steps):
        key = ""
        if step.kind == "dispatch":
            key = "analyse" if step.action == "analyse" else "dispatch"
        elif step.kind == "observe" and index < first_change:
            key = "analyse"
        elif step.kind in {"demo", "tool", "build"}:
            key = "build"
        elif step.kind == "generation":
            key = "generate"
        elif step.kind == "tidy":
            key = "tidy"
        if key and key not in found:
            found[key] = index
    if steps:
        found["done"] = len(steps)
    return tuple(sorted((Chapter(key, index) for key, index in found.items()),
                        key=lambda chapter: (chapter.index, CHAPTERS.index(chapter.key))))


def chapter_at(items: tuple[Chapter, ...], position: int, ended: bool = False) -> str:
    """The chapter the replay is in at entry ``position`` ("done" once it ended)."""
    if ended and items:
        return items[-1].key
    current = ""
    for chapter in items:
        if chapter.key != "done" and chapter.index <= position:
            current = chapter.key
    return current


def step_seconds(step: JournalStep) -> float:
    if step.kind == "user":
        return _SECONDS["user"]
    if step.kind in {"observe", "dispatch"}:
        return _SECONDS[step.kind]
    if step.kind in {"generation", "build"}:
        return _SECONDS.get(step.action, _SECONDS["change"])
    return _SECONDS["change"]


def camera_kind(step: JournalStep) -> str:
    """The shot an entry asks of the camera ("" keeps the one before)."""
    if step.kind == "user":
        return ""
    if step.kind == "observe":
        return "shot" if step.action == "screenshot" else "observe"
    if step.kind == "dispatch":
        return "think"
    if step.kind in {"generation", "build"} and step.action in {"shown", "progress"}:
        return "wait"
    if step.kind in {"generation", "build"} and step.action == "failed":
        return "think"
    return "act"


@dataclass(frozen=True)
class Clip:
    lane: str
    index: int
    start: float
    end: float
    kind: str
    # A generation or build working in the background (drawn hatched, under its entries' clips).
    hatched: bool = False
    # The camera lane's shot kind.
    shot: str = ""


@dataclass(frozen=True)
class Timeline:
    lanes: tuple[str, ...]
    clips: tuple[Clip, ...]
    starts: tuple[float, ...]
    total: float

    def at(self, index: int, fraction: float = 0.) -> float:
        """The timeline's time at entry ``index``, ``fraction`` of the way through it."""
        if not self.starts:
            return 0.
        if index >= len(self.starts):
            return self.total
        index = max(0, index)
        end = self.starts[index + 1] if index + 1 < len(self.starts) else self.total
        return self.starts[index] + (end - self.starts[index]) * max(0., min(1., fraction))

    def index_at(self, time: float) -> int:
        """The entry playing at ``time``."""
        index = 0
        for position, start in enumerate(self.starts):
            if start <= time:
                index = position
        return index


def heroes(steps: tuple[JournalStep, ...]) -> tuple[str, ...]:
    """The heroes (and the Agent, "") in the order they first acted."""
    return tuple(dict.fromkeys(step.actor for step in steps if step.kind != "user"))


def lanes(steps: tuple[JournalStep, ...]) -> tuple[str, ...]:
    you = (USER_ACTOR,) if any(step.kind == "user" for step in steps) else ()
    return heroes(steps) + you + (CAMERA_LANE,)


def timeline(steps: tuple[JournalStep, ...]) -> Timeline:
    starts: list[float] = []
    clips: list[Clip] = []
    clock = 0.
    for index, step in enumerate(steps):
        starts.append(clock)
        clips.append(Clip(step.actor if step.kind != "user" else USER_ACTOR, index, clock, clock + step_seconds(step),
                          step.kind))
        clock += step_seconds(step)
    total = clock
    # Generations and background builds: hatched from the placeholder to where it landed or failed.
    spans: list[Clip] = []
    for index, step in enumerate(steps):
        if step.kind not in {"generation", "build"} or step.action != "shown" or not step.ref:
            continue
        end = next((position for position in range(index + 1, len(steps))
                    if steps[position].ref == step.ref and steps[position].action in {"landed", "failed"}), None)
        until = starts[end] + step_seconds(steps[end]) if end is not None else total
        spans.append(Clip(step.actor, index, starts[index], until, step.kind, hatched=True))
    # The camera: one clip per shot, merged while it stays the same.
    camera: list[Clip] = []
    for index, step in enumerate(steps):
        shot = camera_kind(step) or (camera[-1].shot if camera else "think")
        end = starts[index] + step_seconds(step)
        if camera and camera[-1].shot == shot:
            camera[-1] = Clip(CAMERA_LANE, camera[-1].index, camera[-1].start, end, "camera", shot=shot)
        else:
            camera.append(Clip(CAMERA_LANE, index, starts[index], end, "camera", shot=shot))
    return Timeline(lanes(steps), tuple(spans + clips + camera), tuple(starts), total)


@dataclass(frozen=True)
class OpenBox:
    """A placeholder standing at a point of the replay."""

    ref: str
    kind: str
    actor: str
    shown: int
    target: tuple[float, float, float]
    box: tuple[float, ...]
    turn: float = 0.
    progress: float = -1.
    status: str = ""
    route: str = ""
    name: str = ""


def open_boxes(steps: tuple[JournalStep, ...], position: int) -> tuple[OpenBox, ...]:
    """The placeholders shown among the first ``position`` entries that had not landed or failed by then."""
    boxes: dict[str, OpenBox] = {}
    for index, step in enumerate(steps[:max(0, position)]):
        if step.kind not in {"generation", "build"} or not step.ref:
            continue
        if step.action == "shown" and step.target is not None:
            boxes[step.ref] = OpenBox(step.ref, step.kind, step.actor, index, step.target, step.box or (1., 1., 1.),
                                      step.turn, max(0., step.progress), "", step.value if step.kind == "build" else "",
                                      step.caption)
        elif step.ref in boxes and step.action == "progress":
            item = boxes[step.ref]
            boxes[step.ref] = OpenBox(item.ref, item.kind, item.actor, item.shown, item.target, item.box, item.turn,
                                      max(item.progress, step.progress), step.value or item.status, item.route,
                                      item.name)
        elif step.action in {"landed", "failed"}:
            boxes.pop(step.ref, None)
    return tuple(boxes.values())


def step_objects(step: JournalStep) -> tuple[str, ...]:
    """What an entry is about, for the camera: what it changed or made, else what it looked at."""
    return tuple(dict.fromkeys(step.objects + step.created + step.subjects))[:32]


def signal_session(session_id: str, actor: str) -> str:
    """Each hero's own signal session, so the director's shots and lanes name the right hero."""
    return f"{session_id}\x1f{actor}"


def replay_signals(steps: tuple[JournalStep, ...], index: int, since: float, now: float, session_id: str, *,
                   playing: bool = True, name: Callable[[str], str] = lambda actor: actor,
                   shown: Callable[[JournalStep], bool] = lambda step: True) -> Signals:
    """The signals the director would read live at entry ``index``, which started at clock time ``since``.

    The entry is a running edit (a change, a tidy, a landing), a screenshot or a read, while it plays; standing
    placeholders wait; every hero is a track (``name`` names it). ``shown`` leaves out entries a filter hides.
    """
    if not steps:
        return Signals(now)
    index = max(0, min(len(steps) - 1, index))
    order = [actor for actor in heroes(steps) if actor and actor != USER_ACTOR]
    slots = {actor: position for position, actor in enumerate(order)}
    tracks = tuple(TrackSignal(signal_session(session_id, actor), actor, name(actor), slots[actor])
                   for actor in order)
    step = steps[index]
    marks: list[MarkSignal] = []
    objects = step_objects(step)
    if playing and shown(step) and step.kind != "user":
        kind = camera_kind(step)
        mark_kind = {"act": "edit", "shot": "observe", "observe": "inspect"}.get(kind, "")
        if mark_kind and (objects or mark_kind == "observe"):
            marks.append(MarkSignal(SIGNAL_BASE + step.index, mark_kind, signal_session(session_id, step.actor),
                                    since, 0., objects))
    waits: list[WaitSignal] = []
    standing = list(open_boxes(steps, index))
    if step.kind in {"generation", "build"} and step.action == "shown" and step.target is not None and shown(step):
        standing.append(OpenBox(step.ref, step.kind, step.actor, index, step.target, step.box or (1., 1., 1.)))
    for box in standing:
        dims = tuple(float(value) for value in box.box) if len(box.box) == 3 else ()
        waits.append(WaitSignal(box.ref, signal_session(session_id, box.actor), tuple(box.target),
                                max(dims) if dims else 1., since - (index - box.shown) * .01, box.actor,
                                name(box.actor), dims))
    return Signals(now, tuple(marks), tuple(waits), tracks)


# The replay bar's place on the stage -------------------------------------------------------------------------------

# Unfolded, the bar takes at most these shares of the stage's width and height.
BAR_WIDTH_SHARE = .68
BAR_HEIGHT_SHARE = .62
# A lane never gets shorter than this (design px) when the lanes shrink to fit.
MIN_LANE = 18.

Box = tuple[float, float, float, float]


def place_bar(stage: Box, top: float, size: tuple[float, float],
              offset: tuple[float, float]) -> tuple[float, float, tuple[float, float]]:
    """Where the bar stands: centred on the ``stage`` (x, y, w, h) at ``top``, moved by the user's ``offset`` and kept
    inside the stage. Returns its top left and the offset as kept (the bar never leaves the stage, so a drag past an
    edge does not pile up)."""
    x0, y0, width, height = stage
    default_x = x0 + (width - size[0]) * .5
    default_y = max(y0, top)
    x = max(x0, min(default_x + offset[0], x0 + width - size[0]))
    y = max(y0, min(default_y + offset[1], y0 + height - size[1]))
    return x, y, (x - default_x, y - default_y)


def fit_lanes(fixed: float, lanes: int, lane: float, room: float) -> float:
    """A lane's height so ``fixed`` plus ``lanes`` lanes fit in ``room`` (all in design px), never under MIN_LANE nor
    over ``lane``."""
    if lanes <= 0:
        return lane
    return max(MIN_LANE, min(lane, (room - fixed) / lanes))


__all__ = ["BAR_HEIGHT_SHARE", "BAR_WIDTH_SHARE", "CAMERA_LANE", "CHAPTERS", "Chapter", "Clip", "MIN_LANE", "OpenBox",
           "SIGNAL_BASE", "Timeline", "camera_kind", "chapter_at", "chapters", "fit_lanes", "heroes", "lanes",
           "open_boxes", "place_bar", "replay_signals", "signal_session", "step_objects", "step_seconds", "timeline"]
