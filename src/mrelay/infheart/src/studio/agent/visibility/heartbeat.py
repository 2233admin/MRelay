"""心跳监测: whether each piece of a running task still answers — the model's reply, a background Blender build, a
cloud generation and each hero — so a dead piece shows within seconds instead of after a long timeout.

Pure and thread-safe (no bpy); the backends report here and act on their own stalls, the tracker card and the task bar
read it. Everything is keyed by the conversation the tracker shows (``session_id``: the root of a hero's conversation)
and a ``lane`` inside it.

Backends (any thread)
    ``beat(session_id, lane, kind, note=None, *, actor="", name="", owner="", expected=0.)``
        The lane answered now. The first beat starts watching it; later beats keep its ``actor``/``name``/``owner``
        unless given again. ``note`` (an English msgid of ``i18n/translations/heartbeat.py``, ``CONTEXT``) replaces
        the lane's note when given; ``note_values`` fill its ``{fields}``.
    ``hold(session_id, lane)`` / ``release(session_id, lane)``, or ``with holding(session_id, lane):``
        The lane is busy with work that another lane watches (a hero waiting for its model reply): its quiet time
        does not count while held. Releasing beats.
    ``mark(session_id, lane, state, note="")``
        A backend decided a state itself (``stalled`` once it restarted something); the next beat clears it.
    ``done(session_id, lane)``; ``forget(session_id)`` at the end of the run.
    ``on_action(session_id, lane, callback) -> unsubscribe`` — ``callback(action)`` with ``"wait"`` or ``"skip"``.
    ``on_end(session_id, callback) -> unsubscribe`` — ``callback()`` when the user ends the whole task here.
    ``waited_at(session_id, lane)`` — when the user last chose "wait" (monotonic), for a backend's own clock.

Readers (the draw thread)
    ``snapshot(session_id) -> tuple[LaneState, ...]`` in start order; ``worst(session_id)`` -> ``"ok"``, ``"slow"`` or
    ``"stalled"`` (the task bar's dot); ``by_actor(session_id) -> {actor: worst LaneState}`` (a hero row's dot);
    ``revision`` grows with every change of lanes or notes (states also change with time alone: redraw each second).

The user's answers on a stalled lane (``LaneState.actions``)
    ``wait_more(session_id, lane)`` — keep waiting: the quiet time starts again; ``skip(session_id, lane)`` — give up
    this piece (its backend stops it); ``end(session_id)`` — end the whole task (the host stops the run).

Kinds and thresholds (seconds of quiet: slow, stalled), as the user chose them:
    ``model``      20, 60 — no reply text; at 60 s the round is retried once, then the task pauses ("stalled").
    ``build``      10, 30 — no heartbeat from the background Blender; at 30 s with its CPU idle it is replaced once.
    ``generation`` slow past 1.5 x ``expected`` (when known); stalled after 180 s without a status change.
    ``hero``       30, 90 — no action; at 90 s only that hero stops and the lead takes over its share.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

MODEL = "model"
BUILD = "build"
GENERATION = "generation"
HERO = "hero"
KINDS = (MODEL, BUILD, GENERATION, HERO)
OK, SLOW, STALLED = "ok", "slow", "stalled"
STATES = (OK, SLOW, STALLED)
_RANK = {OK: 0, SLOW: 1, STALLED: 2}
# Seconds of quiet before a lane reads slow and stalled (0: never slow by quiet alone).
THRESHOLDS: dict[str, tuple[float, float]] = {MODEL: (20., 60.), BUILD: (10., 30.), GENERATION: (0., 180.),
                                              HERO: (30., 90.)}
# A generation reads slow once it has run this many times its expected length.
GENERATION_SLOW = 1.5
WAIT, SKIP, END = "wait", "skip", "end"
# What the user may answer on a stalled lane.
STALLED_ACTIONS = (WAIT, SKIP, END)
# The squad runtime puts (session_id, lane) of a hero building at once under this key of its conversation's
# ``__dict__``; the Agent loop holds that lane while the hero waits for its model.
HERO_LANE_KEY = "_heartbeat_hero_lane"


@dataclass(frozen=True)
class LaneState:
    lane: str
    kind: str
    state: str
    # Seconds since the lane last answered (0 while held).
    quiet: float
    note: str = ""
    note_values: tuple[tuple[str, str], ...] = ()
    # The hero (role state id) it belongs to, its display name and the conversation that runs it, when known.
    actor: str = ""
    name: str = ""
    owner: str = ""
    # Seconds since it started.
    age: float = 0.
    held: bool = False
    actions: tuple[str, ...] = ()

    @property
    def values(self) -> dict[str, str]:
        return dict(self.note_values)


@dataclass
class _Lane:
    kind: str
    started: float
    last: float
    actor: str = ""
    name: str = ""
    owner: str = ""
    note: str = ""
    note_values: tuple[tuple[str, str], ...] = ()
    expected: float = 0.
    holds: int = 0
    forced: str = ""
    waited: float = 0.
    handlers: list[Callable[[str], None]] = field(default_factory=list)


def _values(values: dict | None) -> tuple[tuple[str, str], ...]:
    return tuple((str(key), str(value)) for key, value in (values or {}).items())


class Heartbeat:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._lanes: dict[str, dict[str, _Lane]] = {}
        self._ends: dict[str, list[Callable[[], None]]] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    # Backends -------------------------------------------------------------------------------------------------
    def beat(self, session_id: str, lane: str, kind: str, note: str | None = None, *, actor: str = "",
             name: str = "", owner: str = "", expected: float = 0., note_values: dict | None = None,
             now: float | None = None) -> None:
        if not session_id or not lane:
            return
        at = self._clock() if now is None else now
        with self._lock:
            lanes = self._lanes.setdefault(session_id, {})
            item = lanes.get(lane)
            if item is None:
                item = lanes[lane] = _Lane(kind if kind in KINDS else MODEL, at, at)
                self._revision += 1
            item.last = at
            if item.forced:
                item.forced = ""
                self._revision += 1
            if actor:
                item.actor = actor
            if name:
                item.name = name
            if owner:
                item.owner = owner
            if expected > 0:
                item.expected = float(expected)
            if note is not None and (note != item.note or _values(note_values) != item.note_values):
                item.note, item.note_values = note, _values(note_values)
                self._revision += 1

    def hold(self, session_id: str, lane: str) -> None:
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            if item is not None:
                item.holds += 1

    def release(self, session_id: str, lane: str) -> None:
        at = self._clock()
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            if item is not None:
                item.holds = max(0, item.holds - 1)
                item.last = at

    @contextmanager
    def holding(self, session_id: str, lane: str) -> Iterator[None]:
        self.hold(session_id, lane)
        try:
            yield
        finally:
            self.release(session_id, lane)

    def mark(self, session_id: str, lane: str, state: str, note: str = "", *,
             note_values: dict | None = None) -> None:
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            if item is None or state not in STATES:
                return
            item.forced = "" if state == OK else state
            if note:
                item.note, item.note_values = note, _values(note_values)
            self._revision += 1

    def done(self, session_id: str, lane: str) -> None:
        with self._lock:
            lanes = self._lanes.get(session_id)
            if lanes is not None and lanes.pop(lane, None) is not None:
                self._revision += 1
                if not lanes:
                    del self._lanes[session_id]

    def forget(self, session_id: str) -> None:
        with self._lock:
            if self._lanes.pop(session_id, None) is not None:
                self._revision += 1
            self._ends.pop(session_id, None)

    def on_action(self, session_id: str, lane: str, callback: Callable[[str], None]) -> Callable[[], None]:
        """Register what a lane's backend does when the user answers "wait" or "skip" on it."""
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            if item is not None:
                item.handlers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                found = self._lanes.get(session_id, {}).get(lane)
                if found is not None and callback in found.handlers:
                    found.handlers.remove(callback)
        return unsubscribe

    def on_end(self, session_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._ends.setdefault(session_id, []).append(callback)

        def unsubscribe() -> None:
            with self._lock:
                callbacks = self._ends.get(session_id)
                if callbacks is not None and callback in callbacks:
                    callbacks.remove(callback)
        return unsubscribe

    def waited_at(self, session_id: str, lane: str) -> float:
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            return item.waited if item is not None else 0.

    # Readers ------------------------------------------------------------------------------------------------
    def state(self, session_id: str, lane: str, now: float | None = None) -> LaneState | None:
        at = self._clock() if now is None else now
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            return None if item is None else self._read(lane, item, at)

    def snapshot(self, session_id: str, now: float | None = None) -> tuple[LaneState, ...]:
        at = self._clock() if now is None else now
        with self._lock:
            lanes = sorted(self._lanes.get(session_id, {}).items(), key=lambda pair: pair[1].started)
            return tuple(self._read(lane, item, at) for lane, item in lanes)

    def worst(self, session_id: str, now: float | None = None) -> str:
        states = [lane.state for lane in self.snapshot(session_id, now)]
        return max(states, key=_RANK.__getitem__) if states else OK

    def by_actor(self, session_id: str, now: float | None = None) -> dict[str, LaneState]:
        """Each hero's worst lane (lanes with no actor are left out)."""
        result: dict[str, LaneState] = {}
        for lane in self.snapshot(session_id, now):
            if lane.actor and (lane.actor not in result or _RANK[lane.state] > _RANK[result[lane.actor].state]):
                result[lane.actor] = lane
        return result

    def sessions(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._lanes)

    @staticmethod
    def _read(lane: str, item: _Lane, at: float) -> LaneState:
        quiet = 0. if item.holds else max(0., at - item.last)
        slow, stalled = THRESHOLDS.get(item.kind, THRESHOLDS[MODEL])
        state = OK
        if stalled and quiet >= stalled:
            state = STALLED
        elif slow and quiet >= slow:
            state = SLOW
        elif item.kind == GENERATION and item.expected > 0 and at - item.started >= item.expected * GENERATION_SLOW:
            state = SLOW
        if item.forced and _RANK[item.forced] > _RANK[state]:
            state = item.forced
        return LaneState(lane, item.kind, state, round(quiet, 1), item.note, item.note_values, item.actor, item.name,
                         item.owner, round(max(0., at - item.started), 1), item.holds > 0,
                         STALLED_ACTIONS if state == STALLED else ())

    # The user's answers -----------------------------------------------------------------------------------
    def wait_more(self, session_id: str, lane: str) -> None:
        self._answer(session_id, lane, WAIT)

    def skip(self, session_id: str, lane: str) -> None:
        self._answer(session_id, lane, SKIP)

    def end(self, session_id: str) -> None:
        with self._lock:
            callbacks = tuple(self._ends.get(session_id, ()))
        for callback in callbacks:
            callback()

    def _answer(self, session_id: str, lane: str, action: str) -> None:
        at = self._clock()
        with self._lock:
            item = self._lanes.get(session_id, {}).get(lane)
            if item is None:
                return
            if action == WAIT:
                item.last = item.waited = at
                item.forced = ""
            handlers = tuple(item.handlers)
            self._revision += 1
        for handler in handlers:
            handler(action)


HEARTBEAT = Heartbeat()

__all__ = ["BUILD", "END", "GENERATION", "GENERATION_SLOW", "HEARTBEAT", "HERO", "HERO_LANE_KEY", "Heartbeat", "KINDS",
           "LaneState", "MODEL", "OK", "SKIP", "SLOW", "STALLED", "STALLED_ACTIONS", "STATES", "THRESHOLDS", "WAIT"]
