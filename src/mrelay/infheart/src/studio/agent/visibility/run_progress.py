"""How far the running task is and how long it may still take, for every surface that shows it.

The task bar, the camera director's frame line, the heroes' pointer chips and the finish banner all read
``PROGRESS.current()``; nothing here touches Blender. The estimate comes from the user's own past runs
(``run_estimates``) and is corrected by what the run reports while it works (phases, generation progress).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import threading
import time

# The phases of a task, in order; a run may skip some (a single hero has no dispatch).
PHASES = ("analyze", "dispatch", "build", "finish")
# Readers refresh the estimate at most this often (seconds).
REFRESH_EVERY = .25


@dataclass(frozen=True)
class RunProgress:
    """One running task: how far it is (0..1), the time left as a (low, high) range in seconds when known,
    the phase it is in, and the heroes still working when others are done (for "only Leia is left")."""

    session_id: str
    fraction: float
    remaining: tuple[float, float] | None
    phase: str
    elapsed: float
    over_estimate: bool = False
    waiting_on: tuple[str, ...] = ()


class _Progress:
    """The latest progress per running task; written by the runtime, read by drawing code."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, RunProgress] = {}
        self._refresher: Callable[[], None] | None = None
        self._refreshed = 0.

    def set_refresher(self, refresher: Callable[[], None] | None) -> None:
        """The estimator that recomputes every run's progress; readers call it lazily."""
        self._refresher = refresher

    def publish(self, progress: RunProgress) -> None:
        with self._lock:
            self._runs[progress.session_id] = progress

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._runs.pop(session_id, None)

    def current(self, session_id: str = "") -> RunProgress | None:
        """The named task's progress, or the most advanced running one when no session is named."""
        now = time.monotonic()
        if self._refresher is not None and now - self._refreshed >= REFRESH_EVERY:
            self._refreshed = now
            self._refresher()
        with self._lock:
            if session_id:
                return self._runs.get(session_id)
            return max(self._runs.values(), key=lambda run: run.elapsed, default=None)


PROGRESS = _Progress()

__all__ = ["PHASES", "PROGRESS", "REFRESH_EVERY", "RunProgress"]
