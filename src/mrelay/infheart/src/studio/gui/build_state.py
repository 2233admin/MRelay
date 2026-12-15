"""A build placeholder's state as its label, its pin and its beat dot show it.

Pure: the state words, the clock, the color, the label's buttons and the dot's motion. The state itself comes from
``core/generation_placeholders.build_state``: each sign of life beats a build, and one that gave none for
``QUIET_SECONDS`` reads quiet. ``component/generation_placeholder_view.py`` draws labels and pins with these.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..core.generation_placeholders import QUIET_SECONDS, STALE_NOTE, Placeholder, build_state

Color = tuple[float, float, float, float]

WARN: Color = (.941, .706, .161, 1.)
BAD: Color = (1., .365, .365, 1.)
GOOD: Color = (.184, .749, .443, 1.)
# A build its run left unfinished: grey, nothing works on it any more.
UNFINISHED: Color = (.62, .63, .68, 1.)

# How long one beat shows: the dot swells right after a sign of life and settles over this many seconds.
BEAT_PULSE_SECONDS = 1.
# How long a new draft's part ghosts flash after its parts arrived with the latest beat.
PART_FLASH_SECONDS = .65
# States whose label carries the clock (seconds since it started); a landed build needs none, a quiet or stopped
# one reads its state word instead.
_CLOCK_STATES = frozenset({"planning", "writing", "running", "draft", "checking", "waiting"})
# The route icons (gui/components/material_symbols.py): a pin and a label show how the model is made.
_ROUTE_ICONS = {"forma": "creation_forma", "blender": "creation_blender", "generate": "creation_generate"}


@dataclass(frozen=True)
class BuildAction:
    """One button on a build's label: its ``core.generation_placeholders.BUILD_ACTIONS`` key and its word."""

    key: str
    text: str


@dataclass(frozen=True)
class PinStyle:
    """A small pin's look: its color, whether it is dimmed (not started yet), its status dot and, while it runs,
    its progress ring."""

    color: Color
    dim: bool = False
    # "" none, "colour" the pin's own color, "white" a draft landed, "warn" no sign of life, "bad" stopped.
    dot: str = ""
    # Seconds per beat for a beating dot; 0 for a still one.
    pulse: float = 0.
    ring: bool = False
    progress: float = 0.


def clock_text(seconds: float) -> str:
    """How long a build has run, as its label shows it: "0:42", "1:05"."""
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


def state_text(item: Placeholder, now: float, tr: Callable[[str], str]) -> str:
    """A build's state in words: its status and route, by draft and part counts; ``tr`` translates a msgid."""
    state = build_state(item, now)
    if state == "planning":
        return tr("Planning sizes")
    if state == "writing":
        return tr("Agent writing the script")
    if state == "running":
        if item.route == "blender":
            return tr("Background Blender running")
        if item.route == "generate":
            return tr("Generating")
        return tr("Forma running")
    if state == "draft":
        draft = max(1, item.draft)
        parts = len(item.parts)
        if parts:
            return tr("Draft {draft} · {parts} parts").format(draft=draft, parts=parts)
        return tr("Draft {draft}").format(draft=draft)
    if state == "checking":
        return tr("Checking the sizes")
    if state == "waiting":
        return tr("Waiting for your OK")
    if state == "landed":
        return tr("Placed · undo with ⌘Z")
    if state == "quiet":
        return tr("No sign of life for {seconds} s").format(seconds=int(QUIET_SECONDS))
    if state == "dead":
        if item.note == STALE_NOTE:
            return tr(STALE_NOTE)
        if item.route == "blender":
            return tr("Background Blender stopped")
        if item.route == "generate":
            return tr("Generation stopped")
        return tr("Forma stopped")
    if state == "unfinished":
        return tr("Not finished")
    return ""


def shows_clock(state: str) -> bool:
    """Whether a build in ``state`` shows how long it has run."""
    return state in _CLOCK_STATES


def label_text(item: Placeholder, now: float, tr: Callable[[str], str]) -> str:
    """A build label's words: the name, its state, and while it works how long it has run."""
    state = build_state(item, now)
    text = state_text(item, now, tr)
    if not text:
        return item.name
    line = f"{item.name} · {text}"
    if shows_clock(state):
        line += " · " + clock_text(now - item.started)
    return line


def state_actions(state: str) -> tuple[BuildAction, ...]:
    """The buttons a build in ``state`` offers on its label: confirm the approval it waits for, stop a quiet one,
    retry or remove a stopped one."""
    if state == "waiting":
        return (BuildAction("approve", "Go confirm ›"),)
    if state == "quiet":
        return (BuildAction("stop", "Stop"),)
    if state in {"dead", "unfinished"}:
        return (BuildAction("retry", "Retry"), BuildAction("remove", "Remove"))
    return ()


def shows_close(state: str) -> bool:
    """Whether the label keeps its ×: a stopped build offers Remove instead, a landed one nothing."""
    return state not in {"dead", "unfinished", "landed", ""}


def state_color(state: str, base: Color) -> Color:
    """A build's color in ``state``: amber while it waits or went quiet, red once stopped, green once placed;
    otherwise the requesting hero's own color."""
    if state == "dead":
        return BAD
    if state == "unfinished":
        return UNFINISHED
    if state in {"waiting", "quiet"}:
        return WARN
    if state == "landed":
        return GOOD
    return base


def beat_style(state: str) -> str:
    """How a build's beat dot moves: "pulse" while its work lives, "still" while it waits for the user, "hollow"
    after no sign of life, "dead" once its work stopped, "" for a placed one."""
    if state in {"planning", "writing", "running", "draft", "checking"}:
        return "pulse"
    if state == "waiting":
        return "still"
    if state == "quiet":
        return "hollow"
    if state in {"dead", "unfinished"}:
        return "dead"
    return ""


def beat_scale(style: str, age: float) -> float:
    """How far a beating dot is through its swell (1 right after a sign of life, 0 once it settled); 0 for a dot
    that does not beat."""
    if style != "pulse":
        return 0.
    return max(0., 1. - max(0., age) / BEAT_PULSE_SECONDS)


def part_flash(item: Placeholder, now: float) -> float:
    """How bright a draft's part ghosts flash (0–1): its parts arrived with the latest beat."""
    if build_state(item, now) != "draft":
        return 0.
    return max(0., 1. - max(0., now - item.beat) / PART_FLASH_SECONDS)


def route_icon(item: Placeholder) -> str:
    """The material symbol naming how a build's model is made (``gui/material_icon``)."""
    return _ROUTE_ICONS.get(item.route, _ROUTE_ICONS["forma"])


def pin_style(item: Placeholder, now: float, base: Color) -> PinStyle:
    """A build's small pin: its color and dot, dimmed while it plans, ringed with progress while it runs."""
    state = build_state(item, now)
    progress = max(0., min(1., item.progress))
    if state == "planning":
        return PinStyle(base, dim=True)
    if state == "writing":
        return PinStyle(base, dot="colour", pulse=1.)
    if state == "running":
        return PinStyle(base, dot="white", pulse=.45, ring=True, progress=progress)
    if state in {"draft", "checking"}:
        return PinStyle(base, dot="white")
    if state == "landed":
        return PinStyle(GOOD)
    if state == "quiet":
        return PinStyle(WARN, dot="warn")
    if state in {"waiting", "dead"}:
        return PinStyle(BAD, dot="bad", pulse=1. if state == "waiting" else 0.)
    return PinStyle(base)


__all__ = ["BAD", "BEAT_PULSE_SECONDS", "BuildAction", "GOOD", "PART_FLASH_SECONDS", "PinStyle", "WARN", "beat_scale",
           "beat_style", "clock_text", "label_text", "part_flash", "pin_style", "route_icon", "shows_clock",
           "shows_close", "state_actions", "state_color", "state_text"]
