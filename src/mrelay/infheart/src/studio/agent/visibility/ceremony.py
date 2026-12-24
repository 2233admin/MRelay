"""The task ceremony (RPG 接任务 / 交任务): a banner when a chat run starts, a settlement page when it ends.

``CEREMONY`` keeps what the ceremony needs: when each run started, its title, whether it is a demo, how many heroes
it asked for, and its first time estimate (``run_progress``). The runtime publishes starts (``run_started``) and the
Studio's listener publishes ends (``run_finished``); the viewport overlay (``component/ceremony_overlay.py``) plays
the start banner on a ``Banner`` timeline and opens the settlement page (``settlement.py``) or its ``Pill``.

The rest is pure: the banner timeline (it holds, then flies into the tracker card), which variant a run's end shows,
the level a run gets from the settings, the stats (works, time, steps, MVP, how much faster than estimated) and the
loot (the top objects a run made). Nothing here touches Blender; times are clock seconds (``time.monotonic``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math
import threading

from .journal import USER_ACTOR, JournalStep

LEVELS = ("OFF", "SIMPLE", "FULL")
# Run statuses that end with "任务完成"; any other ends with the grey "任务中断".
DONE_STATUSES = frozenset({"completed", "succeeded", "success", "done", "verified"})

# The start card holds START_SECONDS, then leaves over START_LEAVE: it shrinks and flies into the chat's task line
# (or the corner ring when the chat does not show it; it fades when there is neither, or motion is reduced).
START_SECONDS = 1.5
START_LEAVE = .45
# Portraits pop in one after another from PORTRAIT_AT, each PORTRAIT_POP long.
PORTRAIT_AT = .35
PORTRAIT_STEP = .08
PORTRAIT_POP = .3
# The Simple level's "查看结算" pill stays this long.
PILL_SECONDS = 20.
# A run at least this much faster than its estimate says so.
FASTER_MIN = 10.
MAX_LOOT = 6
# Run events kept until the overlay takes them.
MAX_PENDING = 32
MAX_PORTRAITS = 8


@dataclass(frozen=True)
class RunStart:
    session_id: str
    at: float
    title: str = ""
    demo: bool = False
    heroes: int = 0


@dataclass(frozen=True)
class RunEnd:
    session_id: str
    at: float
    status: str
    title: str = ""
    started: float = 0.
    demo: bool = False
    # The first estimate of the whole run's length (seconds), 0 when none came.
    expected: float = 0.
    heroes: int = 0
    # Why it stopped (``settlement.end_reason``); "" for a finished run.
    reason: str = ""
    # The model service that refused when the run paused ("official" or a personal provider); "" when none did.
    provider: str = ""


class Ceremonies:
    """The latest banner to show, and what is known about each run; written from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, RunStart] = {}
        self._estimates: dict[str, float] = {}
        self._pending: list[RunStart | RunEnd] = []
        self._revision = 0

    @property
    def revision(self) -> int:
        return self._revision

    def run_started(self, session_id: str, now: float, *, title: str = "", demo: bool = False,
                    heroes: int = 0) -> RunStart | None:
        if not session_id:
            return None
        start = RunStart(session_id, now, " ".join(str(title or "").split()), bool(demo), max(0, int(heroes)))
        with self._lock:
            self._runs[session_id] = start
            self._estimates.pop(session_id, None)
            self._pending.append(start)
            del self._pending[:-MAX_PENDING]
            self._revision += 1
        return start

    def run_finished(self, session_id: str, now: float, status: str, *, title: str = "",
                     reason: str = "", provider: str = "") -> RunEnd | None:
        """The run ended; a run whose start was never seen still ends with a banner (no time in its stats)."""
        if not session_id:
            return None
        with self._lock:
            start = self._runs.pop(session_id, None)
            expected = self._estimates.pop(session_id, 0.)
            end = RunEnd(session_id, now, str(status or ""), (start.title if start and start.title else
                                                              " ".join(str(title or "").split())),
                         start.at if start else 0., bool(start and start.demo), expected,
                         start.heroes if start else 0, str(reason or ""), str(provider or "")[:80])
            self._pending.append(end)
            del self._pending[:-MAX_PENDING]
            self._revision += 1
        return end

    def note_estimate(self, session_id: str, total: float) -> None:
        """The first estimate of a running run's whole length; later ones do not replace it."""
        if total <= 0 or not math.isfinite(total):
            return
        with self._lock:
            if session_id in self._runs:
                self._estimates.setdefault(session_id, float(total))

    def running(self) -> tuple[RunStart, ...]:
        with self._lock:
            return tuple(self._runs.values())

    def take(self) -> tuple[RunStart | RunEnd, ...]:
        """The run events not handled yet, oldest first: every end (each leaves a settlement) and only the newest
        start (one banner at a time; an older start whose run already ended is dropped)."""
        with self._lock:
            pending, self._pending = self._pending, []
        index = next((index for index in range(len(pending) - 1, -1, -1) if isinstance(pending[index], RunStart)), -1)
        if index >= 0 and any(isinstance(event, RunEnd) and event.session_id == pending[index].session_id
                              for event in pending[index + 1:]):
            index = -1
        return tuple(event for position, event in enumerate(pending)
                     if isinstance(event, RunEnd) or position == index)

    def forget(self) -> None:
        with self._lock:
            self._runs.clear()
            self._estimates.clear()
            self._pending = []


# Levels and variants -----------------------------------------------------------------------------------------
def level_for(demo: bool, demo_level: str, agent_level: str) -> str:
    value = demo_level if demo else agent_level
    return value if value in LEVELS else "OFF"


def finish_variant(status: str) -> str:
    """"done" for a run that finished its task, "stopped" for an interrupted, cancelled or failed one."""
    return "done" if status in DONE_STATUSES else "stopped"


# The banner timeline -----------------------------------------------------------------------------------------
@dataclass
class Banner:
    """The start banner on screen; ``level`` is "FULL" (Simple and Off have none)."""

    level: str
    shown_at: float
    session_id: str = ""
    title: str = ""
    hold_until: float = 0.
    closed: bool = False
    # Where the overlay placed the banner (its top, Studio coordinates); None until it is drawn.
    top: float | None = None

    def __post_init__(self) -> None:
        if not self.hold_until:
            self.hold_until = self.shown_at + START_SECONDS

    def age(self, now: float) -> float:
        return max(0., now - self.shown_at)

    def phase(self, now: float) -> str:
        """"show", "leave" (flying into the tracker card) or "gone"."""
        if self.closed or now >= self.hold_until + START_LEAVE:
            return "gone"
        return "leave" if now >= self.hold_until else "show"

    def leave(self, now: float) -> float:
        """0 while it shows, 1 once it reached the tracker card."""
        if now <= self.hold_until:
            return 0.
        return min(1., (now - self.hold_until) / START_LEAVE)

    def skip(self, now: float) -> None:
        """A click: it leaves now (still flying into the tracker card)."""
        if self.phase(now) == "show":
            self.hold_until = now

    def close(self) -> None:
        self.closed = True


@dataclass
class Pill:
    """The Simple level's small "查看结算" pill for one settlement; it goes after PILL_SECONDS."""

    session_id: str
    key: str
    shown_at: float
    stopped: bool = False
    closed: bool = False
    top: float | None = None

    def phase(self, now: float) -> str:
        return "gone" if self.closed or now >= self.shown_at + PILL_SECONDS else "show"

    def alpha(self, now: float) -> float:
        if self.phase(now) == "gone":
            return 0.
        return max(0., min(1., (now - self.shown_at) / .25, (self.shown_at + PILL_SECONDS - now) / .4))


def flight(box: tuple[float, float, float, float], anchor: tuple[float, float, float, float] | None,
           t: float) -> tuple[tuple[float, float, float, float], float]:
    """Where a leaving banner ``box`` (x0, y0, x1, y1) is at ``t`` (0..1) on its way into ``anchor`` (x, y, w, h),
    and its opacity: it shrinks into the anchor and fades over the last part; without an anchor it only fades."""
    t = max(0., min(1., t))
    if anchor is None:
        return box, 1. - t
    k = t * t * (3. - 2. * t)
    x, y, w, h = anchor
    goal = (x, y, x + w, y + h)
    rect = tuple(a + (b - a) * k for a, b in zip(box, goal))
    return (rect[0], rect[1], rect[2], rect[3]), 1. if t < .6 else max(0., (1. - t) / .4)


def pop(age: float, at: float, length: float) -> float:
    """0 → 1 over ``length`` from ``at`` (an entrance)."""
    if length <= 0:
        return 1. if age >= at else 0.
    return max(0., min(1., (age - at) / length))


def portrait_at(index: int) -> float:
    return PORTRAIT_AT + PORTRAIT_STEP * index


def back_out(t: float) -> float:
    """An overshooting ease for things that pop in."""
    t = max(0., min(1., t))
    c = 1.70158
    return 1. + (c + 1.) * (t - 1.) ** 3 + c * (t - 1.) ** 2


# Stats ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stats:
    works: int
    seconds: float
    steps: int
    mvp: str = ""
    mvp_speaker: dict | None = None
    faster: float = 0.


def scene_steps(steps: Iterable[JournalStep]) -> tuple[JournalStep, ...]:
    """The steps that changed the scene (not the user's own on the stage)."""
    return tuple(step for step in steps if step.kind != "user" and step.actor != USER_ACTOR)


def mvp(steps: Iterable[JournalStep]) -> tuple[str, dict | None]:
    """The hero with the most changes, and its speaker; none when fewer than two heroes changed the scene."""
    counts: dict[str, int] = {}
    speakers: dict[str, dict] = {}
    for step in scene_steps(steps):
        if not step.actor:
            continue
        counts[step.actor] = counts.get(step.actor, 0) + 1
        if step.speaker:
            speakers[step.actor] = step.speaker
    if len(counts) < 2:
        return "", None
    best = max(counts.values())
    actor = next(actor for actor, count in counts.items() if count == best)
    return actor, speakers.get(actor)


def run_stats(steps: Iterable[JournalStep], works: int, end: RunEnd) -> Stats:
    steps = scene_steps(steps)
    seconds = max(0., end.at - end.started) if end.started > 0 else 0.
    actor, speaker = mvp(steps)
    faster = 0.
    if end.expected > 0 and seconds > 0 and end.expected - seconds >= FASTER_MIN:
        faster = end.expected - seconds
    return Stats(max(0, works), seconds, len(steps), actor, speaker, faster)


def clock_text(seconds: float) -> str:
    """"2:41" for a run's length."""
    total = max(0, int(round(seconds)))
    return f"{total // 60}:{total % 60:02d}"


def estimate_span(low: float, high: float) -> tuple[str, int, int]:
    """The estimate in words' units: ("seconds", n, n) under a minute, else ("minutes", low, high)."""
    low, high = max(0., min(low, high)), max(0., max(low, high))
    if high < 60.:
        seconds = max(10, int(math.ceil(high / 10.)) * 10)
        return "seconds", seconds, seconds
    first, last = max(1, int(low // 60)), max(1, int(math.ceil(high / 60.)))
    return "minutes", first, max(first, last)


def faster_span(seconds: float) -> tuple[str, int]:
    """How much faster, in seconds under 90 s (rounded to 5 s), else whole minutes."""
    if seconds < 90.:
        return "seconds", max(5, int(round(seconds / 5.)) * 5)
    return "minutes", int(round(seconds / 60.))


# Placement -----------------------------------------------------------------------------------------------------
def place_band(top: float, bottom: float, blocks: Iterable[tuple[float, float]], height: float) -> float:
    """Where a band ``height`` tall starts between ``top`` and ``bottom`` clear of ``blocks`` (vertical spans that
    other surfaces cover): centred in the tallest free gap, or at that gap's top when the band is taller."""
    spans = sorted((max(top, y0), min(bottom, y1)) for y0, y1 in blocks if y1 > top and y0 < bottom)
    gaps: list[tuple[float, float]] = []
    cursor = top
    for y0, y1 in spans:
        if y0 > cursor:
            gaps.append((cursor, y0))
        cursor = max(cursor, y1)
    if cursor < bottom:
        gaps.append((cursor, bottom))
    if not gaps:
        return max(top, (top + bottom - height) * .5)
    low, high = max(gaps, key=lambda gap: gap[1] - gap[0])
    if high - low <= height:
        return low
    return low + (high - low - height) * .5


def first_gap(top: float, bottom: float, blocks: Iterable[tuple[float, float]], height: float) -> float:
    """The top of the highest free gap at least ``height`` tall (the pill sits there); ``top`` when none is."""
    cursor = top
    for y0, y1 in sorted((max(top, y0), min(bottom, y1)) for y0, y1 in blocks if y1 > top and y0 < bottom):
        if y0 - cursor >= height:
            return cursor
        cursor = max(cursor, y1)
    return cursor if bottom - cursor >= height else top


# Loot ----------------------------------------------------------------------------------------------------------
def made_names(steps: Iterable[JournalStep], edited: Iterable[str] = ()) -> tuple[str, ...]:
    """What a run made: the objects its steps created and did not remove later, oldest first; the objects it
    edited when it created none."""
    made: dict[str, None] = {}
    for step in scene_steps(steps):
        for name in step.created:
            made.setdefault(name, None)
        for name in step.removed:
            made.pop(name, None)
    if made:
        return tuple(made)
    return tuple(dict.fromkeys(name for name in edited if name))


def loot_roots(names: Iterable[str], parent_of: Callable[[str], str]) -> tuple[str, ...]:
    """The top objects of ``names``: a part stands for its outermost parent, each once, in first order.
    ``parent_of`` gives an object's parent name ("" for none or an unknown object)."""
    roots: dict[str, None] = {}
    for name in names:
        root, seen = name, {name}
        parent = parent_of(root)
        while parent and parent not in seen:
            seen.add(parent)
            root, parent = parent, parent_of(parent)
        roots.setdefault(root, None)
    return tuple(roots)


CEREMONY = Ceremonies()

__all__ = ["CEREMONY", "Banner", "Ceremonies", "DONE_STATUSES", "LEVELS", "MAX_LOOT", "MAX_PORTRAITS", "PILL_SECONDS",
           "PORTRAIT_POP", "Pill", "RunEnd", "RunStart", "START_LEAVE", "START_SECONDS", "Stats", "back_out",
           "clock_text", "estimate_span", "faster_span", "finish_variant", "first_gap", "flight", "level_for",
           "loot_roots", "made_names", "mvp", "place_band", "pop", "portrait_at", "run_stats", "scene_steps"]
