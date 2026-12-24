"""What a hero's virtual pointer shows, and when it goes home to the hero's portrait.

The pointer's shape says what the hero does: ``act`` (the cursor, its hand on the scene), ``think`` (the portrait
with a turning arc), ``track`` (a radar by the generation it watches for the user), ``look`` (a magnifier while it
views, inspects or takes a screenshot) and ``rest`` (a quiet cursor: done, nothing to do yet). A hero with nothing
to do for ``IDLE_AFTER`` seconds flies ``home`` into its portrait (which then shows a green standing-by dot) and
flies out again when it gets something to do. Every state holds at least ``MIN_HOLD`` seconds so the shape never
flickers between two quick steps.

Pure: the demo player (``component/demo_player.py``) says each frame what each hero wants (``WANTS``) and draws
the mood ``settle`` returns. Times are clock seconds (``time.monotonic``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

STATES = ("act", "think", "track", "look", "rest", "home")
# What a hero can want this frame: one of the busy states, or "free" (nothing to do).
WANTS = ("act", "think", "track", "look", "free")
MIN_HOLD = 1.0
IDLE_AFTER = 3.0
# How long the flight into the portrait, or out of it, takes.
FLIGHT = .45


@dataclass(frozen=True)
class PointerMood:
    """The state shown and since when; ``free_since`` is when the hero last ran out of things to do (-1 while it
    is busy), and ``from_home`` marks a state that began with the flight out of the portrait."""

    state: str
    since: float
    free_since: float = -1.
    from_home: bool = False

    def flight(self, now: float, reduced: bool = False) -> float:
        """How far the trip into the portrait (``home``) or out of it (``from_home``) is, 0 → 1; 1 when there is
        no trip. Reduced motion jumps: always 1."""
        if reduced or (self.state != "home" and not self.from_home):
            return 1.
        return max(0., min(1., (now - self.since) / FLIGHT))


def settle(previous: PointerMood | None, wanted: str, now: float) -> PointerMood:
    """The mood to show now, from the last one and what the hero wants this frame."""
    if wanted not in WANTS:
        raise ValueError("Unknown pointer want: " + str(wanted))
    if previous is None:
        return PointerMood("rest", now, now) if wanted == "free" else PointerMood(wanted, now)
    if wanted == "free":
        free_since = previous.free_since if previous.free_since >= 0. else now
        target = "home" if now - free_since >= IDLE_AFTER or previous.state == "home" else "rest"
    else:
        free_since, target = -1., wanted
    if target == previous.state or now - previous.since < MIN_HOLD:
        return replace(previous, free_since=free_since) if free_since != previous.free_since else previous
    return PointerMood(target, now, free_since, from_home=previous.state == "home")


def ease(t: float) -> float:
    """Ease in and out for the flights."""
    t = max(0., min(1., t))
    return t * t * (3. - 2. * t)


__all__ = ["FLIGHT", "IDLE_AFTER", "MIN_HOLD", "PointerMood", "STATES", "WANTS", "ease", "settle"]
