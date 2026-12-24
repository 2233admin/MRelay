"""Land Agent results on Blender's main thread in waves: one result per frame, one Undo step per wave.

Tools queue what they land here: Forma drafts, background Blender builds, generated scene slots and automatic
rebuilds. A timer on the main thread lands at most one queued item per tick, through the Agent data operator
without an Undo step of its own, so the viewport keeps drawing between items. Items that land within a second
of each other form a wave: the wave stays open while more items arrive within ``GRACE_SECONDS`` of the last one,
for at most ``WAVE_SECONDS``, and then ends with one Undo step (``bas.agent_landing_wave``), so one Ctrl+Z takes
back the whole wave. A wave whose items all failed leaves no Undo step; partial success keeps the landed items.

Until its wave ends, a landed item is in the file without an Undo step. An undo in that window would step back
past it and take the step before it too, so Blender's ``undo_pre`` gives the open wave its step first
(``end_wave_before_undo``); a redo loads a state from before the wave, so the wave ends there without one.

Nothing here imports bpy at module level: the queue logic runs with an injected lander, committer and clock in
tests, and the Blender side (``LANDINGS``) imports Blender lazily.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

from ....logger import logger
from .blender_scene.json_types import JsonObject

# A wave lasts at most this long from its first landing (seconds).
WAVE_SECONDS = 1.0
# An open wave waits this long after its last landing for another item before it ends.
GRACE_SECONDS = 0.25
# The main-thread timer's interval while there is work (one item per tick).
TICK_SECONDS = 1.0 / 60.0
# A wave's Undo step name: ``bas.agent_landing_wave``'s label (kept equal by a test), also when an undo ends a wave.
WAVE_UNDO_NAME = "InfHeartOS · Land Results"

Lander = Callable[[str, JsonObject], JsonObject]
Committer = Callable[[int], None]
Waker = Callable[[], None]


@dataclass(eq=False)
class LandingTicket:
    """One queued landing and, once it ran, its result or error."""

    kind: str
    payload: JsonObject
    owner: str
    on_done: Callable[[LandingTicket], None] | None = None
    valid: Callable[[], bool] | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    queued_at: float = 0.0
    landed_at: float = -1.0
    wave: int = 0
    result: JsonObject | None = None
    error: str = ""
    withdrawn: bool = False

    @property
    def done(self) -> bool:
        return self.landed_at >= 0 or self.withdrawn

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.error and bool(self.result.get("applied"))


class LandingQueue:
    """Queued landings and the open wave. ``tick`` runs on Blender's main thread; ``enqueue`` on any thread."""

    def __init__(self, lander: Lander, committer: Committer, *, clock: Callable[[], float] = time.monotonic,
                 wake: Waker | None = None) -> None:
        self._lander = lander
        self._committer = committer
        self._clock = clock
        self._wake = wake
        self._lock = threading.Lock()
        self._queue: deque[LandingTicket] = deque()
        self._wave = 0
        self._wave_started = -1.0
        self._wave_last = 0.0
        self._wave_tickets: list[LandingTicket] = []

    def enqueue(self, kind: str, payload: JsonObject, *, owner: str,
                on_done: Callable[[LandingTicket], None] | None = None,
                valid: Callable[[], bool] | None = None) -> LandingTicket:
        ticket = LandingTicket(kind, payload, owner, on_done, valid, queued_at=self._clock())
        with self._lock:
            self._queue.append(ticket)
            if self._wave_started >= 0:
                self._wave_last = max(self._wave_last, ticket.queued_at)
        if self._wake is not None:
            self._wake()
        return ticket

    def pending(self, owner: str | None = None) -> int:
        with self._lock:
            return sum(1 for ticket in self._queue if owner is None or ticket.owner == owner)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._wave_started >= 0

    def withdraw(self, ticket: LandingTicket) -> bool:
        """Take a queued ticket out before it lands (its owner stopped or closed the result)."""
        with self._lock:
            if ticket not in self._queue:
                return False
            self._queue.remove(ticket)
            ticket.withdrawn = True
        self._finish(ticket)
        return True

    def withdraw_owner(self, owner: str | None = None) -> int:
        """Take every queued ticket of ``owner`` (of everyone for None) out before it lands."""
        with self._lock:
            taken = [ticket for ticket in self._queue if owner is None or ticket.owner == owner]
            for ticket in taken:
                self._queue.remove(ticket)
                ticket.withdrawn = True
        for ticket in taken:
            self._finish(ticket)
        return len(taken)

    def tick(self) -> float | None:
        """Main thread: end a complete wave, else land the next item. Seconds to the next tick, None when idle."""
        now = self._clock()
        closing: list[LandingTicket] | None = None
        ticket: LandingTicket | None = None
        with self._lock:
            if self._wave_started >= 0 and (now - self._wave_started >= WAVE_SECONDS
                                            or (not self._queue and now - self._wave_last >= GRACE_SECONDS)):
                closing, self._wave_tickets = self._wave_tickets, []
                self._wave_started = -1.0
            elif self._queue:
                ticket = self._queue.popleft()
                if self._wave_started < 0:
                    self._wave += 1
                    self._wave_started = now
                ticket.wave = self._wave
            idle = closing is None and ticket is None and self._wave_started < 0 and not self._queue
        if closing is not None:
            self._commit(closing)
        elif ticket is not None:
            self._land(ticket)
        if idle:
            return None
        return TICK_SECONDS

    def seal(self) -> list[LandingTicket]:
        """Main thread: end the open wave now without its Undo step and return the tickets that landed in it.

        Blender is about to undo or redo; the caller decides whether those tickets get their step first. Queued
        items stay queued and start the next wave.
        """
        with self._lock:
            closing, self._wave_tickets = self._wave_tickets, []
            self._wave_started = -1.0
        return closing

    def flush(self) -> None:
        """Main thread: land everything queued as one wave and end it now (native checks and shutdown)."""
        while True:
            closing: list[LandingTicket] = []
            with self._lock:
                ticket = self._queue.popleft() if self._queue else None
                if ticket is not None:
                    if self._wave_started < 0:
                        self._wave += 1
                        self._wave_started = self._clock()
                    ticket.wave = self._wave
                else:
                    closing, self._wave_tickets = self._wave_tickets, []
                    self._wave_started = -1.0
            if ticket is None:
                self._commit(closing)
                return
            self._land(ticket)

    def _land(self, ticket: LandingTicket) -> None:
        if ticket.valid is not None and not ticket.valid():
            ticket.error = "The Blender project changed before this result landed; it was not placed."
        else:
            try:
                ticket.result = self._lander(ticket.kind, ticket.payload)
            except Exception as exc:  # Every lander failure becomes this ticket's error; the wave goes on.
                ticket.error = str(exc) or type(exc).__name__
        ticket.landed_at = self._clock()
        with self._lock:
            self._wave_last = ticket.landed_at
            self._wave_tickets.append(ticket)
        self._finish(ticket)

    def _commit(self, tickets: list[LandingTicket]) -> None:
        applied = sum(1 for ticket in tickets if ticket.ok)
        if not applied:
            return
        try:
            self._committer(applied)
        except Exception:  # The items stay; they join the next Undo step instead of their own.
            logger.exception("Could not close the landing wave with an Undo step")

    @staticmethod
    def _finish(ticket: LandingTicket) -> None:
        if ticket.on_done is None:
            return
        try:
            ticket.on_done(ticket)
        except Exception:  # A listener never stops the queue.
            logger.exception("A landing listener failed")


def _blender_land(kind: str, payload: JsonObject) -> JsonObject:
    # The operator module imports the scene-tool executors, which load after this module.
    from ....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action(kind, payload, undo=False)


def _blender_commit(count: int) -> None:
    import bpy

    bpy.ops.bas.agent_landing_wave("EXEC_DEFAULT", True, count=count)


def end_wave_before_undo() -> None:
    """Main thread, Blender's ``undo_pre``: push the open wave's Undo step so the undo takes back just that wave.

    Blender undoes from the newest step it holds; a step pushed here becomes that step. An operator's own undo
    push is off while Blender undoes, so this pushes directly.
    """
    if not any(ticket.ok for ticket in LANDINGS.seal()):
        return
    import bpy

    try:
        bpy.ops.ed.undo_push(message=WAVE_UNDO_NAME)
    except RuntimeError:  # No window to push in: the undo then steps back as it would have without this.
        logger.exception("Could not give the landing wave its Undo step before an undo")


def end_wave_before_redo() -> None:
    """Main thread, Blender's ``redo_pre``: end the open wave without a step.

    A step pushed now would cut off the redo steps the user is stepping into, and the redo replaces the file's
    state with one from before the wave anyway.
    """
    landed = sum(1 for ticket in LANDINGS.seal() if ticket.ok)
    if landed:
        logger.warning("A redo replaced %d Agent results that had just landed", landed)


def _tick_timer() -> float | None:
    try:
        return LANDINGS.tick()
    except Exception:  # A timer that raises is never called again; keep landing.
        logger.exception("The landing queue failed a tick")
        return TICK_SECONDS


def _ensure_timer() -> None:
    import bpy

    if not bpy.app.timers.is_registered(_tick_timer):
        bpy.app.timers.register(_tick_timer, first_interval=0.0)


def _blender_wake() -> None:
    if threading.current_thread() is threading.main_thread():
        _ensure_timer()
        return
    from ....timer import Timer

    Timer.put(_ensure_timer)


LANDINGS = LandingQueue(_blender_land, _blender_commit, wake=_blender_wake)


__all__ = [
    "GRACE_SECONDS",
    "LANDINGS",
    "LandingQueue",
    "LandingTicket",
    "TICK_SECONDS",
    "WAVE_SECONDS",
    "WAVE_UNDO_NAME",
    "end_wave_before_redo",
    "end_wave_before_undo",
]
