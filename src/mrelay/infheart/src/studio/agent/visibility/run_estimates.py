"""Time-left estimates from the user's own past runs, published to ``run_progress.PROGRESS``.

A run is tracked from start to finish; its phase is read from what the heroes do (a crew forming is the dispatch,
a working placeholder or an edit is the build, every hero done is the finish). Finished runs are kept as a short
history next to the user's data, and the next run of the same kind (demo or Agent, one hero or several) is
estimated from the middle half of those durations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
import time

from ...core.generation_placeholders import PLACEHOLDERS
from .crew import CREW
from .presence import PRESENCE
from .run_progress import PHASES, PROGRESS, RunProgress

logger = logging.getLogger(__name__)

# Runs kept per user; older ones fall off.
HISTORY_MAX = 200
# Fewer matching runs than this and the estimate falls back to all runs of the kind, then to the defaults.
MIN_SAMPLES = 3
# (low, high) seconds when the user has no history yet.
DEFAULTS = {"agent": (45., 180.), "demo": (90., 300.)}
# Each phase's share of the bar: a run never shows less than its phase's start nor more than its end.
_BANDS = {"analyze": (0., .15), "dispatch": (.15, .25), "build": (.25, .9), "finish": (.9, .99)}
# Shorter runs than this teach nothing (a stopped question, an instant answer).
_MIN_RECORD = 5.
_FILE = Path("metrics") / "run_estimates.json"
_FINISHED = frozenset({"done", "stopped", "failed", "undone"})


def hero_bucket(heroes: int) -> str:
    """Runs are compared by how many heroes worked: one, two or three, four and more."""
    return "1" if heroes <= 1 else "2-3" if heroes <= 3 else "4+"


@dataclass(frozen=True)
class Record:
    kind: str
    heroes: int
    duration: float
    # Seconds from the start at which each phase began.
    phases: dict[str, float] = field(default_factory=dict)


def _quartiles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    last = len(ordered) - 1

    def at(share: float) -> float:
        spot = share * last
        low = int(spot)
        high = min(low + 1, last)
        return ordered[low] + (ordered[high] - ordered[low]) * (spot - low)

    return at(.25), at(.75)


def estimate(records: list[Record], kind: str, heroes: int) -> tuple[float, float]:
    """(low, high) seconds for a run of this kind: the middle half of the closest matching past runs."""
    same_kind = [record for record in records if record.kind == kind]
    bucket = hero_bucket(heroes)
    for pool in ([record for record in same_kind if hero_bucket(record.heroes) == bucket], same_kind):
        if len(pool) >= MIN_SAMPLES:
            low, high = _quartiles([record.duration for record in pool[-40:]])
            return low, max(high, low * 1.2)
    return DEFAULTS.get(kind, DEFAULTS["agent"])


# The start card's three blocks (分析 · 建模生成 · 收尾) before the user has runs to learn from.
DEFAULT_SHARES = (.2, .6, .2)
_MIN_SHARE = .1


def phase_shares(records: list[Record], kind: str, heroes: int) -> tuple[float, float, float]:
    """(analysis, building, wrap-up) as shares of a run of this kind, from the closest matching past runs that
    reached their build phase; the default split while there are too few."""
    same_kind = [record for record in records if record.kind == kind and record.duration > 0.
                 and "build" in record.phases]
    bucket = hero_bucket(heroes)
    for pool in ([record for record in same_kind if hero_bucket(record.heroes) == bucket], same_kind):
        if len(pool) < MIN_SAMPLES:
            continue
        sums = [0., 0., 0.]
        for record in pool[-40:]:
            build = min(record.duration, max(0., record.phases["build"]))
            finish = min(record.duration, max(build, record.phases.get("finish", record.duration)))
            sums[0] += build / record.duration
            sums[2] += (record.duration - finish) / record.duration
            sums[1] += (finish - build) / record.duration
        shares = [max(_MIN_SHARE, value / len(pool[-40:])) for value in sums]
        total = sum(shares)
        return shares[0] / total, shares[1] / total, shares[2] / total
    return DEFAULT_SHARES


@dataclass
class _Tracked:
    kind: str
    started: float
    phase: str = "analyze"
    phases: dict[str, float] = field(default_factory=lambda: {"analyze": 0.})
    heroes: int = 1
    waiting_on: tuple[str, ...] = ()


def progress_of(session_id: str, run: _Tracked, low: float, high: float, now: float) -> RunProgress:
    """How far the run looks: the elapsed share of the expected time, held inside its phase's band."""
    elapsed = max(0., now - run.started)
    middle = (low + high) / 2.
    start, end = _BANDS[run.phase]
    fraction = min(end, max(start, elapsed / middle if middle > 0. else start))
    over = elapsed > high
    remaining = None if over else (max(0., low - elapsed), max(0., high - elapsed))
    return RunProgress(session_id, fraction, remaining, run.phase, elapsed, over, run.waiting_on)


class RunEstimates:
    """Tracks the running tasks and keeps the history; ``refresh`` publishes their progress."""

    def __init__(self, path: Path | None = None, clock=time.monotonic) -> None:
        self._lock = threading.Lock()
        self._path = path
        self._clock = clock
        self._records: list[Record] | None = None
        self._runs: dict[str, _Tracked] = {}
        # The last few finished runs' (duration, phase start times), for the finish window's film frames.
        self._ended: dict[str, tuple[float, dict[str, float]]] = {}

    # History
    def use_folder(self, data_dir: Path) -> None:
        """Keep the history in the Agent's data folder (the service names it when it starts)."""
        path = Path(data_dir) / _FILE
        with self._lock:
            if path != self._path:
                self._path = path
                self._records = None

    def _file(self) -> Path | None:
        return self._path

    def records(self) -> list[Record]:
        if self._records is None:
            self._records = self._load()
        return self._records

    def _load(self) -> list[Record]:
        path = self._file()
        if path is None:
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as error:
            logger.warning("Run history at %s could not be read: %s", path, error)
            return []
        records = []
        for item in raw if isinstance(raw, list) else ():
            try:
                phases = {str(key): float(value) for key, value in dict(item.get("phases") or {}).items()}
                records.append(Record(str(item["kind"]), int(item["heroes"]), float(item["duration"]), phases))
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        return records[-HISTORY_MAX:]

    def _save(self) -> None:
        path = self._file()
        if path is None:
            return
        data = [{"kind": record.kind, "heroes": record.heroes, "duration": round(record.duration, 1),
                 "phases": {key: round(value, 1) for key, value in record.phases.items()}}
                for record in self.records()]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        except OSError as error:
            logger.warning("Run history at %s could not be saved: %s", path, error)

    # Runs
    def start(self, session_id: str, *, demo: bool) -> None:
        with self._lock:
            self._runs[session_id] = _Tracked("demo" if demo else "agent", self._clock())

    def finish(self, session_id: str, status: str) -> None:
        """Forget the run; a run that completed by itself teaches the next estimate."""
        with self._lock:
            run = self._runs.pop(session_id, None)
            PROGRESS.forget(session_id)
            if run is None:
                return
            duration = self._clock() - run.started
            self._ended[session_id] = (duration, dict(run.phases))
            for old in tuple(self._ended)[:-8]:
                self._ended.pop(old, None)
            if status != "completed" or duration < _MIN_RECORD:
                return
            records = self.records()
            records.append(Record(run.kind, run.heroes, duration, dict(run.phases)))
            del records[:-HISTORY_MAX]
            self._save()

    def observe(self, session_id: str, *, crew: tuple[tuple[str, str], ...] | None, building: bool,
                now: float | None = None) -> None:
        """Move the run's phase on (never back). ``crew`` lists (name, status) per hero when a crew formed."""
        now = self._clock() if now is None else now
        with self._lock:
            run = self._runs.get(session_id)
            if run is None:
                return
            phase = "analyze"
            waiting: tuple[str, ...] = ()
            if crew:
                run.heroes = max(run.heroes, len(crew))
                working = tuple(name for name, status in crew if status not in _FINISHED)
                if not working:
                    phase = "finish"
                elif building or any(status in _FINISHED for _, status in crew):
                    phase = "build"
                else:
                    phase = "dispatch"
                if len(crew) > 1 and len(working) < len(crew):
                    waiting = working
            elif building:
                phase = "build"
            if PHASES.index(phase) > PHASES.index(run.phase):
                run.phase = phase
                run.phases.setdefault(phase, round(now - run.started, 1))
            run.waiting_on = waiting

    def set_phase(self, session_id: str, phase: str) -> None:
        """The runtime knows better (the final answer is being written): move straight to ``phase``."""
        if phase not in PHASES:
            return
        with self._lock:
            run = self._runs.get(session_id)
            if run is not None and PHASES.index(phase) > PHASES.index(run.phase):
                run.phase = phase
                run.phases.setdefault(phase, round(self._clock() - run.started, 1))

    def refresh(self) -> None:
        """Read the heroes, move each run's phase on and publish its progress."""
        now = self._clock()
        with self._lock:
            sessions = tuple(self._runs)
        if not sessions:
            return
        building = {mark.session_id for mark in PRESENCE.marks(now) if mark.kind == "edit"}
        building |= {item.session_id for item in PLACEHOLDERS.all() if item.working}
        for session_id in sessions:
            state = CREW.get(session_id)
            crew = tuple((member.name, member.status) for member in state.members) if state else None
            self.observe(session_id, crew=crew, building=session_id in building, now=now)
        with self._lock:
            records = self.records()
            for session_id in sessions:
                run = self._runs.get(session_id)
                if run is None:
                    continue
                low, high = estimate(records, run.kind, run.heroes)
                PROGRESS.publish(progress_of(session_id, run, low, high, now))

    def ended(self, session_id: str) -> tuple[float, dict[str, float]] | None:
        """A finished run's (duration, seconds from its start at which each phase began), while kept."""
        with self._lock:
            return self._ended.get(session_id)

    def shares(self, *, demo: bool, heroes: int) -> tuple[float, float, float]:
        """The start card's block shares for a run of this kind (``phase_shares``)."""
        with self._lock:
            return phase_shares(self.records(), "demo" if demo else "agent", heroes)

    def reset(self) -> None:
        with self._lock:
            for session_id in self._runs:
                PROGRESS.forget(session_id)
            self._runs.clear()
            self._records = None


ESTIMATES = RunEstimates()
PROGRESS.set_refresher(ESTIMATES.refresh)

__all__ = ["DEFAULTS", "DEFAULT_SHARES", "ESTIMATES", "HISTORY_MAX", "MIN_SAMPLES", "Record", "RunEstimates", "estimate", "phase_shares",
           "hero_bucket", "progress_of"]
