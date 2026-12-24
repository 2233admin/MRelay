"""The finish window's clock and numbers, and a running task's progress share; pure Python (no imgui, no Blender).

The window (``component/finish_window.py``) closes by itself ``WINDOW_SECONDS`` after it opens. The count waits while
the pointer is on it or its replay is being saved, and starts again from the top once the replay is saved, so there is
time to watch it. The user can keep it (保持, or by dragging it): it then stays until closed, and letting go of 保持
starts the count again from the top. Its three numbers are the objectives done of all, the time and the works, counting up as they land.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .ceremony import clock_text
from .quest import QuestState
from .run_progress import RunProgress
from .settlement import Settlement

WINDOW_SECONDS = 15.
# The longest step one frame may take off the count (a stalled frame does not eat the window).
MAX_STEP = .25


@dataclass
class FinishClock:
    left: float = WINDOW_SECONDS
    tick: float = 0.
    # When the window started folding into the chat (monotonic seconds); None while it shows.
    closing: float | None = None
    hovered: bool = False
    # The replay video as last seen: "", "saving" or "saved".
    film: str = ""
    # Kept by the user (保持 or a drag): no count until let go.
    kept: bool = False

    def reset(self, now: float) -> None:
        self.left, self.tick, self.closing, self.hovered, self.film, self.kept = (WINDOW_SECONDS, now, None, False,
                                                                                  "", False)

    def keep(self, kept: bool = True) -> None:
        """保持: stop counting; let go, it counts from the top again."""
        if self.kept and not kept:
            self.left = WINDOW_SECONDS
        self.kept = kept

    def step(self, now: float, film: str) -> str:
        """Count down to ``now``; returns why the count waits ("kept", "saving", "hovered") or "". Sets ``closing`` when the
        time is up."""
        dt = max(0., min(MAX_STEP, now - self.tick))
        self.tick = now
        if film == "saved" and self.film != "saved":
            self.left = WINDOW_SECONDS
        self.film = film
        if self.closing is not None:
            return ""
        if self.kept:
            return "kept"
        if film == "saving":
            return "saving"
        if self.hovered:
            return "hovered"
        self.left -= dt
        if self.left <= 0.:
            self.left = 0.
            self.closing = now
        return ""

    def fold(self, now: float) -> None:
        if self.closing is None:
            self.closing = now

    @property
    def share(self) -> float:
        return max(0., min(1., self.left / WINDOW_SECONDS))

    @property
    def seconds(self) -> int:
        """The whole seconds the corner shows."""
        return max(0, math.ceil(self.left - 1e-6))


def stat_values(page: Settlement) -> list[tuple[str, str, float, float]]:
    """(key, kind, value, total) of the window's numbers: objectives done of all, time, works."""
    items = []
    if page.total:
        items.append(("goals", "ratio", float(page.done), float(page.total)))
    if page.seconds > 0:
        items.append(("time", "time", float(page.seconds), 0.))
    items.append(("works", "count", float(page.works), 0.))
    return items


def stat_text(kind: str, value: float, total: float, k: float = 1.) -> str:
    """A number at ``k`` (0..1) of its way up: "2/3", "1:51", "3"."""
    shown = value * max(0., min(1., k))
    if kind == "ratio":
        return f"{int(round(shown))}/{int(total)}"
    if kind == "time":
        return clock_text(shown)
    return str(int(round(shown)))


def run_share(state: QuestState, progress: RunProgress | None) -> float:
    """How far a running task is (0..1): the runtime's estimate when it has one, else the objectives done."""
    if progress is not None and progress.fraction > 0:
        return max(0., min(1., progress.fraction))
    return state.done / state.total if state.total else 0.


__all__ = ["FinishClock", "MAX_STEP", "WINDOW_SECONDS", "run_share", "stat_text", "stat_values"]
