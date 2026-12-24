"""大师运镜: which shot the viewport camera takes while an Agent works.

The director reads the live signals other parts already publish and picks one shot at a time:

* a viewport screenshot (an ``observe`` mark) → ``shot``: the camera settles and the shutter fires;
* an edit (an ``edit`` mark, or a demo hero's object) → ``act``: push in on what changes;
* a generation placeholder still working → ``wait``: whip to it and circle slowly; after a long wait the camera
  tours what is ready and what is still coming (``tour``);
* a read (``inspect``) → ``observe``: a slow orbit;
* nothing visible → ``think``: the camera breathes where it is.

When the last run ends, ``reveal`` pulls back over everything the run made, then ``replay`` revisits its edits one
by one (highlights) and the reveal returns. A shot holds at least ``HOLD`` seconds unless the shutter fires.

Heroes working side by side are lanes (``lanes``): what each hero does now, for the multi-hero views. Live switching
(``set_live``) cuts between them; following (``set_follow``) stays on one hero, the one ``follow`` names.

Nothing here touches Blender: ``collect`` reads the buses and the executor (``gui/camera_director.py``) moves
the camera. Times are clock seconds (``time.monotonic``).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import threading
import time
from typing import TYPE_CHECKING

from ...core.generation_placeholders import PLACEHOLDERS
from .demo import DEMO
from .presence import PRESENCE

if TYPE_CHECKING:
    from bpy.types import Object

INTENSITIES = ("OFF", "CALM", "CINEMATIC")
SHOT_KINDS = ("observe", "think", "act", "shot", "wait", "tour", "reveal", "replay")

# Run statuses that end a sequence with its closing; any other stops the camera where it is.
COMPLETED = frozenset({"completed"})
# A shot stays at least this long before another (not the shutter) takes over.
HOLD = 1.2
# The shutter shot lasts this long after a screenshot starts.
SHUTTER = 2.0
# An edit keeps the camera this long after it ends.
EDIT_LINGER = 1.6
# After this long on one wait, the camera tours; each stop lasts TOUR_STEP.
TOUR_AFTER = 8.0
TOUR_STEP = 4.0
# The reveal after a run, each highlight and the reveal that closes the replay.
REVEAL = 6.0
REPLAY_STEP = 2.4
REPLAY_MAX = 4
CLOSE = 2.5
# Remembered edits per run.
_MAX_EDITS = 64
# Live switching (导播轮切): a hero stays on air at least LIVE_HOLD seconds; with nobody else acting, an acting hero
# keeps the air up to LIVE_STAY seconds before the cut moves on.
LIVE_HOLD = 4.0
LIVE_STAY = 9.0


@dataclass(frozen=True)
class Subject:
    """What a shot looks at: scene objects by name, or a box standing at ``point`` (bottom centre) ``size`` tall.
    Empty: wherever the camera looks now."""

    objects: tuple[str, ...] = ()
    point: tuple[float, float, float] | None = None
    size: float = 0.
    dims: tuple[float, float, float] = ()

    @property
    def empty(self) -> bool:
        return not self.objects and self.point is None


@dataclass(frozen=True)
class Shot:
    kind: str
    subject: Subject = Subject()
    started: float = 0.
    # The hero it follows (speaker id) and its name and color slot, when one is known.
    actor: str = ""
    name: str = ""
    slot: int = -1
    caption: str = ""
    # The slate's take number: one more for every new shot of a run.
    take: int = 0
    # The last shot of the closing sequence: the camera stays there.
    final: bool = False

    def same(self, other: Shot | None) -> bool:
        return other is not None and (self.kind, self.subject, self.actor) == (other.kind, other.subject, other.actor)


@dataclass(frozen=True)
class MarkSignal:
    id: int
    kind: str
    session_id: str
    started: float
    ended: float = 0.
    objects: tuple[str, ...] = ()

    @property
    def running(self) -> bool:
        return self.ended <= 0.


@dataclass(frozen=True)
class WaitSignal:
    id: str
    session_id: str
    point: tuple[float, float, float]
    size: float
    started: float
    actor: str = ""
    name: str = ""
    dims: tuple[float, float, float] = ()


@dataclass(frozen=True)
class TrackSignal:
    session_id: str
    actor: str = ""
    name: str = ""
    slot: int = -1
    focus: str = ""
    caption: str = ""
    waiting: bool = False


@dataclass(frozen=True)
class Signals:
    now: float
    marks: tuple[MarkSignal, ...] = ()
    waits: tuple[WaitSignal, ...] = ()
    tracks: tuple[TrackSignal, ...] = ()


@dataclass(frozen=True)
class Settings:
    demo: str = "CINEMATIC"
    agent: str = "OFF"
    tour: bool = True
    highlights: bool = True


@dataclass
class _Run:
    session_id: str
    demo: bool
    started: float
    ended: float = 0.
    edits: list[tuple[float, tuple[str, ...]]] = field(default_factory=list)
    status: str = ""


@dataclass(frozen=True)
class Lane:
    """One hero's corner of the stage: what it does now and what it looks at."""

    key: str
    actor: str
    name: str
    slot: int
    kind: str
    subject: Subject
    caption: str = ""
    since: float = 0.


def intensity_of(settings: Settings, demo: bool) -> str:
    value = settings.demo if demo else settings.agent
    return value if value in INTENSITIES else "OFF"


def _stronger(a: str, b: str) -> str:
    return a if INTENSITIES.index(a) >= INTENSITIES.index(b) else b


class Director:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}
        self._seen_edits: set[int] = set()
        self._shot: Shot | None = None
        self._take = 0
        # The closing sequence after the last run: (start, shots with their lengths), and its intensity.
        self._closing: tuple[float, tuple[tuple[Shot, float], ...] | None] | None = None
        # How the last sequence ended (a run status) and when: a stopped one has no closing.
        self._ended: tuple[str, float] = ("", 0.)
        self._wait_since: dict[str, float] = {}
        self._intensity = "OFF"
        # Live switching: the camera follows one lane at a time (``set_live``); the lane on air and since when.
        self._live = False
        self._on_air = ""
        self._on_air_since = 0.
        # Following one hero (跟拍): the lane the user picked, else the first that acted; kept for the sequence.
        self._follow = False
        self._followed = ""

    # Runs ---------------------------------------------------------------------------------------------------
    def run_started(self, session_id: str, now: float, *, demo: bool) -> None:
        with self._lock:
            if not any(run.ended <= 0. for run in self._runs.values()):
                # A fresh sequence: the closing of an earlier one stops and its finished runs go.
                self._closing = None
                self._ended = ("", 0.)
                self._runs = {key: run for key, run in self._runs.items() if run.ended <= 0.}
                self._seen_edits.clear()
                self._take = 0
            self._runs[session_id] = _Run(session_id, bool(demo), now)

    def run_finished(self, session_id: str, now: float, status: str = "completed") -> None:
        """A run ended; once none is left the closing sequence starts (built on the next ``update``). When any run
        of the sequence stopped (interrupted, cancelled, failed, incomplete) there is no closing: the camera stays."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.ended > 0.:
                return
            run.ended = now
            run.status = str(status or "completed")
            if any(other.ended <= 0. for other in self._runs.values()):
                return
            stopped = [other.status for other in self._runs.values() if other.status not in COMPLETED]
            self._ended = (stopped[0] if stopped else "completed", now)
            self._closing = None if stopped else (now, None)
            self._shot = None

    def last_end(self) -> tuple[str, float]:
        """How the last sequence ended (``completed``, ``interrupted``, ``cancelled``, ``error``, ``incomplete``)
        and when (monotonic); ``("", 0.)`` before any ended."""
        with self._lock:
            return self._ended

    def active(self) -> bool:
        with self._lock:
            return any(run.ended <= 0. for run in self._runs.values()) or self._closing is not None

    def forget(self) -> None:
        """Drop every run and shot (the Studio closed, the file changed)."""
        with self._lock:
            self._runs.clear()
            self._seen_edits.clear()
            self._shot = None
            self._closing = None
            self._ended = ("", 0.)
            self._wait_since.clear()
            self._on_air = ""
            self._followed = ""

    # Live switching -----------------------------------------------------------------------------------------
    def set_live(self, enabled: bool) -> None:
        """Cut between heroes like a live broadcast: with two lanes or more, each shot follows the lane on air."""
        with self._lock:
            enabled = bool(enabled)
            if enabled != self._live:
                self._live = enabled
                self._on_air = ""

    @property
    def on_air(self) -> str:
        """The key of the lane the camera follows in live switching; empty otherwise."""
        return self._on_air if self._live else ""

    def set_follow(self, enabled: bool) -> None:
        """Stay on one hero (跟拍): with two lanes or more, each shot follows the followed lane."""
        with self._lock:
            self._follow = bool(enabled)

    def follow(self, key: str) -> None:
        """Follow this hero (a lane key: its actor, or its session without one) from the next shot."""
        with self._lock:
            self._followed = str(key)

    @property
    def followed(self) -> str:
        """The key of the lane the camera follows while following one hero; empty otherwise."""
        return self._followed if self._follow else ""

    def made(self) -> tuple[str, ...]:
        """Every object the runs of this sequence edited, oldest first, once each."""
        with self._lock:
            return self._made()

    def _made(self) -> tuple[str, ...]:
        names: dict[str, None] = {}
        for run in self._runs.values():
            for _at, objects in run.edits:
                for name in objects:
                    names.setdefault(name, None)
        return tuple(names)

    def _closing_shots(self, settings: Settings) -> tuple[tuple[Shot, float], ...]:
        made = self._made()
        whole = Subject(objects=made)
        shots: list[tuple[Shot, float]] = [(Shot("reveal", whole), REVEAL)]
        if settings.highlights:
            moments: list[tuple[float, tuple[str, ...]]] = []
            for run in self._runs.values():
                moments.extend(run.edits)
            moments.sort()
            picked: list[tuple[str, ...]] = []
            for _at, objects in moments:
                if objects and (not picked or picked[-1] != objects):
                    picked.append(objects)
            # The last edits are the freshest; keep their order.
            unique: list[tuple[str, ...]] = []
            for objects in reversed(picked):
                if objects not in unique:
                    unique.append(objects)
                if len(unique) >= REPLAY_MAX:
                    break
            if len(unique) >= 2:
                for objects in reversed(unique):
                    shots.append((Shot("replay", Subject(objects=objects)), REPLAY_STEP))
                shots.append((Shot("reveal", whole), CLOSE))
        last, length = shots[-1]
        shots[-1] = (replace(last, final=True), length)
        return tuple(shots)

    # Shots --------------------------------------------------------------------------------------------------
    @property
    def intensity(self) -> str:
        return self._intensity

    def update(self, signals: Signals, settings: Settings) -> Shot | None:
        """The shot the camera takes now; None when the director is idle."""
        with self._lock:
            now = signals.now
            running = [run for run in self._runs.values() if run.ended <= 0.]
            self._note_edits(signals, running)
            if running:
                intensity = "OFF"
                for run in running:
                    intensity = _stronger(intensity, intensity_of(settings, run.demo))
                self._intensity = intensity
                if intensity == "OFF":
                    self._shot = None
                    return None
                return self._take_shot(self._pick(signals, settings), now)
            closing = self._closing
            if closing is None:
                self._intensity = "OFF"
                self._shot = None
                return None
            intensity = "OFF"
            for run in self._runs.values():
                intensity = _stronger(intensity, intensity_of(settings, run.demo))
            self._intensity = intensity
            if intensity == "OFF":
                self._closing = None
                return None
            start, shots = closing
            if shots is None:
                shots = self._closing_shots(settings)
                self._closing = (start, shots)
            at = start
            for shot, length in shots:
                if now < at + length or shot.final:
                    current = replace(shot, started=at)
                    if self._shot is None or not current.same(self._shot) or self._shot.started != at:
                        self._take += 1
                    self._shot = replace(current, take=self._take)
                    return self._shot
                at += length
            return self._shot

    def end_closing(self) -> None:
        """The camera left the closing shot (the user moved it, or the end setting took it home)."""
        with self._lock:
            self._closing = None
            self._shot = None
            self._intensity = "OFF"

    def _note_edits(self, signals: Signals, running: list[_Run]) -> None:
        if not running:
            return
        for mark in signals.marks:
            if mark.kind != "edit" or not mark.objects or mark.id in self._seen_edits:
                continue
            self._seen_edits.add(mark.id)
            owners = [run for run in running if run.session_id == mark.session_id] or running
            for run in owners:
                run.edits.append((mark.started, tuple(mark.objects)))
                del run.edits[:-_MAX_EDITS]

    def _take_shot(self, candidate: Shot, now: float) -> Shot:
        current = self._shot
        if candidate.same(current):
            return current
        if current is not None and candidate.kind != "shot" and now - current.started < HOLD:
            return current
        self._take += 1
        self._shot = replace(candidate, started=now, take=self._take)
        return self._shot

    def _pick(self, signals: Signals, settings: Settings) -> Shot:
        now = signals.now
        if self._follow:
            lane = self._follow_lane(signals)
            if lane is not None:
                return self._lane_shot(lane)
        elif self._live:
            lane = self._live_lane(signals)
            if lane is not None:
                return self._lane_shot(lane)
        tracks = {track.session_id: track for track in signals.tracks}

        def hero(session_id: str) -> dict:
            track = tracks.get(session_id)
            if track is None:
                return {}
            return {"actor": track.actor, "name": track.name, "slot": track.slot, "caption": track.caption}

        shutter = [mark for mark in signals.marks
                   if mark.kind == "observe" and now - mark.started <= SHUTTER]
        if shutter:
            mark = max(shutter, key=lambda item: item.started)
            return Shot("shot", Subject(objects=mark.objects), **hero(mark.session_id))
        edits = [mark for mark in signals.marks if mark.kind == "edit" and mark.objects
                 and (mark.running or now - mark.ended <= EDIT_LINGER)]
        if edits:
            mark = max(edits, key=lambda item: item.started)
            return Shot("act", Subject(objects=mark.objects), **hero(mark.session_id))
        focused = [track for track in signals.tracks if track.focus and not track.waiting]
        if focused:
            track = focused[-1]
            return Shot("act", Subject(objects=(track.focus,)), actor=track.actor, name=track.name, slot=track.slot,
                        caption=track.caption)
        # Placeholders a finished run left behind are nobody's work any more: the camera does not wait on them.
        ended = {run.session_id for run in self._runs.values() if run.ended > 0.}
        waits = sorted((wait for wait in signals.waits if wait.session_id not in ended), key=lambda item: item.started)
        live = {wait.id for wait in waits}
        for key in [key for key in self._wait_since if key not in live]:
            del self._wait_since[key]
        if waits:
            for wait in waits:
                self._wait_since.setdefault(wait.id, now)
            newest = waits[-1]
            waited = now - min(self._wait_since[wait.id] for wait in waits)
            if settings.tour and waited >= TOUR_AFTER:
                stops: list[Shot] = [self._wait_shot(wait, "tour") for wait in waits]
                made = self._made()
                if made:
                    stops.insert(0, Shot("tour", Subject(objects=made)))
                index = int((waited - TOUR_AFTER) // TOUR_STEP) % len(stops)
                return stops[index]
            return self._wait_shot(newest, "wait")
        reads = [mark for mark in signals.marks if mark.kind == "inspect"]
        if reads:
            mark = max(reads, key=lambda item: item.started)
            return Shot("observe", Subject(objects=mark.objects), **hero(mark.session_id))
        made = self._made()
        return Shot("think", Subject(objects=made[-8:]))

    @staticmethod
    def _wait_shot(wait: WaitSignal, kind: str) -> Shot:
        return Shot(kind, Subject(point=wait.point, size=wait.size, dims=wait.dims), actor=wait.actor, name=wait.name)

    def _live_lane(self, signals: Signals) -> Lane | None:
        """The lane on air: it holds LIVE_HOLD, then the cut goes to the newest acting hero or the next in line."""
        now = signals.now
        lanes = self.lanes(signals)
        if len(lanes) < 2:
            self._on_air = ""
            return None
        by_key = {lane.key: lane for lane in lanes}
        current = by_key.get(self._on_air)
        if current is not None:
            held = now - self._on_air_since
            acting = [lane for lane in lanes if lane.kind in {"act", "shot"} and lane.key != current.key]
            if held < LIVE_HOLD or (not acting and current.kind in {"act", "shot"} and held < LIVE_STAY):
                return current
            if acting:
                chosen = max(acting, key=lambda lane: lane.since)
            else:
                keys = [lane.key for lane in lanes]
                chosen = lanes[(keys.index(current.key) + 1) % len(lanes)]
        else:
            acting = [lane for lane in lanes if lane.kind in {"act", "shot"}]
            chosen = max(acting, key=lambda lane: lane.since) if acting else lanes[0]
        self._on_air, self._on_air_since = chosen.key, now
        return chosen

    def _follow_lane(self, signals: Signals) -> Lane | None:
        """The followed lane; without a choice (or once it left) the newest acting hero, else the first, which then
        stays followed."""
        lanes = self.lanes(signals)
        if len(lanes) < 2:
            return None
        for lane in lanes:
            if lane.key == self._followed:
                return lane
        acting = [lane for lane in lanes if lane.kind in {"act", "shot"}]
        chosen = max(acting, key=lambda lane: lane.since) if acting else lanes[0]
        self._followed = chosen.key
        return chosen

    @staticmethod
    def _lane_shot(lane: Lane) -> Shot:
        kind = lane.kind if lane.kind in {"act", "shot", "wait"} else ("think" if lane.subject.empty else "observe")
        return Shot(kind, lane.subject, actor=lane.actor, name=lane.name, slot=lane.slot, caption=lane.caption)

    # Lanes --------------------------------------------------------------------------------------------------
    def lanes(self, signals: Signals) -> tuple[Lane, ...]:
        """Each hero on stage and what it does now, in the order heroes came."""
        now = signals.now
        lanes: dict[str, Lane] = {}
        order: list[str] = []
        sessions: dict[str, str] = {}
        for track in signals.tracks:
            key = track.actor or track.session_id
            sessions[track.session_id] = key
            if key not in lanes:
                order.append(key)
            subject = Subject(objects=(track.focus,)) if track.focus else Subject()
            kind = "act" if track.focus and not track.waiting else "think"
            lanes[key] = Lane(key, track.actor, track.name, track.slot, kind, subject, track.caption)
        for wait in sorted(signals.waits, key=lambda item: item.started):
            key = wait.actor or wait.session_id
            if key not in lanes:
                order.append(key)
                lanes[key] = Lane(key, wait.actor, wait.name, -1, "wait",
                                  Subject(point=wait.point, size=wait.size, dims=wait.dims), since=wait.started)
            elif lanes[key].kind == "think":
                lanes[key] = replace(lanes[key], kind="wait", since=wait.started,
                                     subject=Subject(point=wait.point, size=wait.size, dims=wait.dims))
        for mark in sorted(signals.marks, key=lambda item: item.started):
            key = sessions.get(mark.session_id, mark.session_id)
            if key not in lanes:
                continue
            fresh = mark.running or now - mark.ended <= EDIT_LINGER
            if mark.kind == "edit" and mark.objects and fresh:
                lanes[key] = replace(lanes[key], kind="act", subject=Subject(objects=mark.objects), since=mark.started)
            elif mark.kind == "observe" and now - mark.started <= SHUTTER:
                lanes[key] = replace(lanes[key], kind="shot", since=mark.started)
        return tuple(lanes[key] for key in order)


class ReplaySource:
    """While the whole-task replay plays (``component/demo_replay.py``), its own signals stand in for the live buses,
    and the objects it shows stand in for the scene's by name (``gui/camera_director.subject_points``)."""

    def __init__(self) -> None:
        self._signals: Callable[[float], Signals] | None = None
        self._lookup: Callable[[str], Object | None] | None = None

    def set(self, signals: Callable[[float], Signals] | None,
            lookup: Callable[[str], Object | None] | None = None) -> None:
        self._signals, self._lookup = signals, lookup

    @property
    def active(self) -> bool:
        return self._signals is not None

    def read(self, now: float) -> Signals | None:
        signals = self._signals
        return signals(now) if signals is not None else None

    def object(self, name: str) -> Object | None:
        lookup = self._lookup
        return lookup(name) if lookup is not None else None


REPLAY_SOURCE = ReplaySource()


def collect(now: float | None = None) -> Signals:
    """Read the presence marks, the working placeholders and the demo tracks (the replay's own while it plays)."""
    now = time.monotonic() if now is None else now
    replayed = REPLAY_SOURCE.read(now)
    if replayed is not None:
        return replayed
    marks = tuple(MarkSignal(mark.id, mark.kind, mark.session_id, mark.started_at, mark.ended_at,
                             tuple(mark.objects)) for mark in PRESENCE.marks(now))
    waits = []
    for item in PLACEHOLDERS.all():
        if not item.working or item.attached:
            continue
        dims = tuple(item.dims) if len(item.dims) == 3 else ()
        waits.append(WaitSignal(item.id, item.session_id, tuple(item.location), float(item.size or 1.),
                                float(item.started), item.actor, item.actor_name, dims))
    tracks = []
    for demo in DEMO.tracks():
        if demo.status != "playing":
            continue
        speaker = demo.speaker or {}
        name = str(speaker.get("name") or speaker.get("title") or "")
        caption = demo.step.caption if demo.steps else ""
        tracks.append(TrackSignal(demo.session_id, demo.actor, name, demo.slot, demo.focus, caption,
                                  bool(demo.waiting)))
    return Signals(now, marks, tuple(waits), tuple(tracks))


DIRECTOR = Director()

__all__ = ["CLOSE", "COMPLETED", "DIRECTOR", "Director", "HOLD", "INTENSITIES", "LIVE_HOLD", "LIVE_STAY", "Lane", "MarkSignal",
           "REPLAY_MAX", "REPLAY_SOURCE", "REPLAY_STEP", "REVEAL", "ReplaySource", "SHOT_KINDS", "SHUTTER", "Settings", "Shot", "Signals", "Subject",
           "TOUR_AFTER", "TOUR_STEP", "TrackSignal", "WaitSignal", "collect", "intensity_of"]
