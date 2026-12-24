"""What the task journal learns by watching: generations, background builds, the Agent's looks and the lead's split.

The journal (``journal.py``) records scene tools' edits and demo steps where they happen. Generations and background
builds happen elsewhere (a worker thread submits, the main thread lands), so their entries come from watching the
placeholders (``core/generation_placeholders.py``): ``PlaceholderWatch`` turns successive readings into events:

* ``shown``: a placeholder appeared (its box, where it stands, whose it is);
* ``progress``: a generation passed 25, 50 or 75 %, or a build changed state (at most ``MAX_BUILD_PROGRESS``);
* ``landed``: the result became scene objects (their names);
* ``failed``: it failed or was cancelled.

``MarkWatch`` does the same for the presence marks: a finished screenshot, or a read of named objects, once each (a
read of the same objects within ``READ_JOIN_SECONDS`` is the same look). ``record_dispatch`` journals the lead's
split. Pure Python: the Blender side (``tools/blender_scene/journal_events.py``) reads the scene for boxes and
points, and writes the snapshots of landed objects.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass

from ...core.generation_placeholders import MANUAL_OWNER, Placeholder
from .journal import TaskJournal
from .presence import Mark

GENERATION_MILESTONES = (.25, .5, .75)
MAX_BUILD_PROGRESS = 6
READ_JOIN_SECONDS = 10.
# Build states worth an entry of their own (planning is the start; quiet and dead are troubles, not progress).
PROGRESS_STATES = frozenset({"writing", "running", "draft", "checking", "waiting"})
_MAX_REMEMBERED = 256


@dataclass(frozen=True)
class PlaceholderEvent:
    kind: str  # "generation" or "build"
    action: str  # "shown", "progress", "landed", "failed"
    session_id: str
    ref: str
    name: str
    actor: str = ""
    actor_name: str = ""
    location: tuple[float, float, float] = (0., 0., 0.)
    box: tuple[float, float, float] = (1., 1., 1.)
    turn: float = 0.
    route: str = ""
    progress: float = -1.
    status: str = ""
    objects: tuple[str, ...] = ()
    error: str = ""


@dataclass
class _Seen:
    milestone: int = 0
    status: str = ""
    updates: int = 0
    done: bool = False


def placeholder_box(item: Placeholder) -> tuple[float, float, float]:
    """A placeholder's width, depth and height in meters (a board is a thin upright slab)."""
    if item.build and len(item.dims) == 3:
        return tuple(float(value) for value in item.dims)
    size = max(.05, float(item.size or 1.))
    if item.board:
        return size * max(.2, float(item.aspect)), size * .04, size
    return size, size, size


class PlaceholderWatch:
    """Successive readings of the placeholders become journal events, each one once."""

    def __init__(self) -> None:
        self._seen: OrderedDict[str, _Seen] = OrderedDict()

    def observe(self, items: Iterable[Placeholder]) -> list[PlaceholderEvent]:
        events: list[PlaceholderEvent] = []
        for item in items:
            if item.session_id in {"", MANUAL_OWNER} or item.attached or item.dropped:
                continue
            seen = self._seen.get(item.id)
            if seen is None:
                seen = self._seen[item.id] = _Seen(status=item.status)
                events.append(self._event(item, "shown"))
                while len(self._seen) > _MAX_REMEMBERED:
                    self._seen.popitem(last=False)
            if seen.done:
                continue
            if item.stage == "placed":
                seen.done = True
                events.append(self._event(item, "landed", objects=tuple(item.placed)))
                continue
            if item.failed:
                seen.done = True
                events.append(self._event(item, "failed", error=item.error))
                continue
            if item.build:
                if (item.status != seen.status and item.status in PROGRESS_STATES
                        and seen.updates < MAX_BUILD_PROGRESS):
                    seen.updates += 1
                    events.append(self._event(item, "progress", status=item.status))
                seen.status = item.status
                continue
            reached = sum(1 for milestone in GENERATION_MILESTONES if item.progress >= milestone)
            if reached > seen.milestone:
                seen.milestone = reached
                events.append(self._event(item, "progress", progress=GENERATION_MILESTONES[reached - 1]))
        return events

    @staticmethod
    def _event(item: Placeholder, action: str, *, progress: float = -1., status: str = "",
               objects: tuple[str, ...] = (), error: str = "") -> PlaceholderEvent:
        return PlaceholderEvent("build" if item.build else "generation", action, item.session_id, item.id, item.name,
                                item.actor, item.actor_name, tuple(item.location), placeholder_box(item),
                                float(item.rotation_z), item.route, progress, status, objects, error[:160])

    def forget(self) -> None:
        self._seen.clear()


@dataclass(frozen=True)
class LookEvent:
    session_id: str
    action: str  # "screenshot" or "read"
    objects: tuple[str, ...] = ()
    area_key: int = 0
    window_key: int = 0


class MarkWatch:
    """Finished screenshots and reads of named objects, once each."""

    def __init__(self) -> None:
        self._seen: OrderedDict[int, None] = OrderedDict()
        self._last_read: dict[str, tuple[tuple[str, ...], float]] = {}

    def observe(self, marks: Iterable[Mark]) -> list[LookEvent]:
        events: list[LookEvent] = []
        for mark in marks:
            if mark.kind not in {"observe", "inspect"} or mark.running or mark.id in self._seen:
                continue
            self._seen[mark.id] = None
            while len(self._seen) > _MAX_REMEMBERED:
                self._seen.popitem(last=False)
            if not mark.session_id:
                continue
            if mark.kind == "observe":
                events.append(LookEvent(mark.session_id, "screenshot", tuple(mark.objects), mark.area_key,
                                        mark.window_key))
                continue
            objects = tuple(mark.objects)
            if not objects:
                continue
            last = self._last_read.get(mark.session_id)
            self._last_read[mark.session_id] = (objects, mark.started_at)
            if last is not None and last[0] == objects and mark.started_at - last[1] < READ_JOIN_SECONDS:
                continue
            events.append(LookEvent(mark.session_id, "read", objects))
        return events

    def forget(self) -> None:
        self._seen.clear()
        self._last_read.clear()


def _spot(values: list | tuple) -> tuple[float, float, float] | None:
    if isinstance(values, (list, tuple)) and len(values) == 3:
        try:
            return tuple(float(value) for value in values)
        except (TypeError, ValueError):
            return None
    return None


def record_dispatch(journal: TaskJournal, session_id: str, summary: str, heroes: list[dict]) -> int:
    """The lead's split: its analysis on the lead's row (the first hero), then each hero's share on its own row,
    pointing where the share stands. Returns how many entries were written."""
    if not session_id or not heroes:
        return 0
    written = 0

    def speaker_of(hero: dict) -> dict:
        speaker = hero.get("speaker")
        speaker = dict(speaker) if isinstance(speaker, dict) else {}
        speaker.setdefault("name", str(hero.get("name", "")))
        if hero.get("avatar"):
            speaker.setdefault("avatar", str(hero["avatar"]))
        return speaker

    lead = heroes[0]
    if journal.record(session_id, "dispatch", str(summary or ""), actor=str(lead.get("state_id", "")),
                      speaker=speaker_of(lead), action="analyse", value=str(len(heroes))) is not None:
        written += 1
    for hero in heroes:
        spots = hero.get("spots") or ()
        spot = _spot(spots[0]) if spots else None
        label = str(hero.get("assignment_label") or hero.get("assignment") or "")
        if journal.record(session_id, "dispatch", label, actor=str(hero.get("state_id", "")),
                          speaker=speaker_of(hero), action="assign", target=spot,
                          subjects=tuple(str(part) for part in (hero.get("parts") or ())[:16])) is not None:
            written += 1
    return written


__all__ = ["GENERATION_MILESTONES", "LookEvent", "MAX_BUILD_PROGRESS", "MarkWatch", "PROGRESS_STATES",
           "PlaceholderEvent", "PlaceholderWatch", "READ_JOIN_SECONDS", "placeholder_box", "record_dispatch"]
