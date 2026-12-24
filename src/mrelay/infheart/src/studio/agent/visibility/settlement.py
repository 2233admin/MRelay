"""The settlement (结算) of a finished or interrupted task: what its page and its chat card show.

Built once when a run ends (``component/ceremony_overlay.py``) from the run's end, its stats, its quest state
(``quest.py``) and its journal, then saved with the session (``Session.settlements``, keyed by the message the run
ended on) so the chat card can reopen the page after a restart. Pure Python: nothing here touches Blender.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

from .ceremony import RunEnd, Stats, finish_variant, scene_steps
from .journal import JournalStep
from .quest import QuestState

# Settlements a session keeps (oldest go first), and what one keeps.
LIMIT = 50
MAX_OBJECTIVES = 40
MAX_HEROES = 8
MAX_LOOT_NAMES = 12
_TEXT = 200
PHASES = ("analyze", "dispatch", "build", "finish")
# Why a run stopped, as its page, the tracker and the chat card say it:
# cancelled (the user stopped it), balance / auth / service_busy (the account or the service paused it),
# file_switch (another file was opened), interrupted (Blender or the add-on exited), verify (its own check failed),
# stalled (something stopped answering), error, unfinished (the turn ended with work left).
REASONS = ("cancelled", "balance", "auth", "service_busy", "file_switch", "interrupted", "verify", "stalled",
           "error", "unfinished")
# Each reason's words (English msgids in the ceremony's translation context).
REASON_WORDS = {
    "cancelled": "You stopped the task", "balance": "Account balance ran out", "auth": "Sign-in expired",
    "service_busy": "The service is busy", "file_switch": "Another file was opened",
    "interrupted": "Blender closed during the task", "verify": "The final check did not pass",
    "stalled": "A step stopped responding", "error": "An error stopped it", "unfinished": "The turn ended with work left",
}
# Pause checkpoints that name the reason themselves.
_PAUSES = frozenset({"balance", "auth", "service_busy", "file_switch", "stalled"})


@dataclass(frozen=True)
class ObjectiveRow:
    text: str
    status: str
    seconds: float = 0.
    # The journal entry (of the task's steps) the replay jumps to for it; -1 when none.
    step: int = -1
    # "analyze", "dispatch", "build" or "finish" for a row made from a phase (the run had no task list): the page
    # shows that phase's word instead of ``text``.
    phase: str = ""


@dataclass(frozen=True)
class Contribution:
    actor: str
    name: str
    changes: int


@dataclass(frozen=True)
class LootMark:
    """When a work was made (seconds from the run's start), in which phase (0 分析, 1 建模·生成, 2 收尾) and, when a
    hero on an external agent made it, that agent's name ("Codex")."""
    seconds: float = 0.
    phase: int = 1
    agent: str = ""


@dataclass(frozen=True)
class Settlement:
    session_id: str
    # "done" (任务完成) or "stopped" (任务中断).
    variant: str
    title: str = ""
    demo: bool = False
    heroes: int = 0
    seconds: float = 0.
    faster: float = 0.
    works: int = 0
    steps: int = 0
    mvp: str = ""
    objectives: tuple[ObjectiveRow, ...] = ()
    contributions: tuple[Contribution, ...] = ()
    loot: tuple[str, ...] = ()
    loot_total: int = 0
    # The journal task it replays (-1: none) and the message it hangs under in the chat.
    task: int = -1
    key: str = ""
    # Wall-clock seconds when the run ended.
    at: float = 0.
    # Why it stopped (one of ``REASONS``); "" for a finished run.
    reason: str = ""
    # One per ``loot`` name, in the same order (the finish window's film frames).
    marks: tuple[LootMark, ...] = ()
    # The model service that refused when the run paused ("official" or a personal provider); "" when none did
    # (older records too, read as the official service).
    provider: str = ""

    @property
    def official(self) -> bool:
        """The run stopped on the official service (Genesis CP), not the user's own API key."""
        return self.provider in ("", "official")

    def mark(self, name: str) -> LootMark | None:
        index = self.loot.index(name) if name in self.loot else -1
        return self.marks[index] if 0 <= index < len(self.marks) else None

    @property
    def stopped(self) -> bool:
        return self.variant != "done"

    @property
    def done(self) -> int:
        return sum(1 for row in self.objectives if row.status == "completed")

    @property
    def total(self) -> int:
        return sum(1 for row in self.objectives if row.status != "cancelled")

    @property
    def unfinished(self) -> tuple[ObjectiveRow, ...]:
        return tuple(row for row in self.objectives if row.status in ("pending", "in_progress", "unconfirmed"))

    @property
    def worth_showing(self) -> bool:
        """A run that changed, made or planned something; a plain chat answer leaves no settlement."""
        return bool(self.steps or self.works or self.objectives)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id, "variant": self.variant, "title": self.title, "demo": self.demo,
            "heroes": self.heroes, "seconds": round(self.seconds, 2), "faster": round(self.faster, 2),
            "works": self.works, "steps": self.steps, "mvp": self.mvp,
            "objectives": [{"text": row.text, "status": row.status, "seconds": round(row.seconds, 2),
                            "step": row.step, "phase": row.phase} for row in self.objectives],
            "contributions": [{"actor": item.actor, "name": item.name, "changes": item.changes}
                              for item in self.contributions],
            "loot": list(self.loot), "loot_total": self.loot_total, "task": self.task, "key": self.key,
            "at": self.at, "reason": self.reason, "provider": self.provider,
            "marks": [{"seconds": round(mark.seconds, 1), "phase": mark.phase, "agent": mark.agent}
                      for mark in self.marks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Settlement | None:
        """A saved settlement; None when it is not one."""
        if not isinstance(data, dict) or not isinstance(data.get("session_id"), str) or not data["session_id"]:
            return None
        objectives = tuple(
            ObjectiveRow(_text(item.get("text")), _status(item.get("status")), _number(item.get("seconds")),
                         _index(item.get("step")), _phase(item.get("phase")))
            for item in _items(data.get("objectives"), MAX_OBJECTIVES) if _text(item.get("text")))
        contributions = tuple(
            Contribution(_text(item.get("actor")), _text(item.get("name")), _count(item.get("changes")))
            for item in _items(data.get("contributions"), MAX_HEROES) if _text(item.get("actor")))
        loot = data.get("loot")
        names = tuple(_text(name) for name in loot[:MAX_LOOT_NAMES] if isinstance(name, str) and name) \
            if isinstance(loot, list) else ()
        return cls(data["session_id"][:256], "done" if data.get("variant") == "done" else "stopped",
                   _text(data.get("title")), data.get("demo") is True, _count(data.get("heroes")),
                   _number(data.get("seconds")), _number(data.get("faster")), _count(data.get("works")),
                   _count(data.get("steps")), _text(data.get("mvp")), objectives, contributions, names,
                   max(len(names), _count(data.get("loot_total"))), _index(data.get("task")),
                   _text(data.get("key"), 256), _number(data.get("at")), _reason(data.get("reason")),
                   tuple(LootMark(_number(item.get("seconds")), min(2, _count(item.get("phase"))),
                                  _text(item.get("agent"), 40))
                         for item in _items(data.get("marks"), MAX_LOOT_NAMES))[:len(names)],
                   _text(data.get("provider"), 80))


def objective_rows(state: QuestState | None, steps: tuple[JournalStep, ...]) -> tuple[ObjectiveRow, ...]:
    """The quest's objectives with their time and the journal entry each started at (for the replay)."""
    if state is None:
        return ()
    rows = []
    for objective in state.objectives[:MAX_OBJECTIVES]:
        step = -1
        if objective.started > 0:
            step = next((index for index, item in enumerate(steps) if item.at >= objective.started), -1)
        rows.append(ObjectiveRow(" ".join(str(objective.text).split())[:_TEXT], _status(objective.status),
                                 objective.seconds, step, _phase(objective.phase)))
    return tuple(rows)


def loot_marks(names: Iterable[str], steps: Iterable[JournalStep], started: float, duration: float,
               phases: dict[str, float] | None, root_of: Callable[[str], str] = lambda name: name,
               agent_of: Callable[[JournalStep], str] = lambda step: "") -> tuple[LootMark, ...]:
    """Each work's mark: the first step that created it (or one of its parts, ``root_of`` names the work a part
    belongs to), its time from ``started`` (the first step's time when unknown), and its phase: the run's own phase
    times when known (seconds from the start at which "build" and "finish" began), else by its share of the run."""
    steps = tuple(scene_steps(steps))
    start = started if started > 0. else (steps[0].at if steps else 0.)
    made: dict[str, JournalStep] = {}
    for step in steps:
        for name in step.created:
            made.setdefault(root_of(name), step)
    marks = []
    for name in names:
        step = made.get(name)
        seconds = max(0., step.at - start) if step is not None else 0.
        marks.append(LootMark(round(seconds, 1), phase_at(seconds, duration, phases),
                              agent_of(step) if step is not None else ""))
    return tuple(marks)


def phase_at(seconds: float, duration: float, phases: dict[str, float] | None) -> int:
    """0 分析, 1 建模·生成 or 2 收尾 at ``seconds`` into a run."""
    if phases and "build" in phases:
        if "finish" in phases and seconds >= phases["finish"]:
            return 2
        return 1 if seconds >= phases["build"] else 0
    share = seconds / duration if duration > 0. else .5
    return 0 if share < .2 else 2 if share >= .8 else 1


def stopped_at(page: Settlement) -> ObjectiveRow | None:
    """The objective a stopped run stopped on: the one in progress, else the first not done; None when none."""
    current = next((row for row in page.objectives if row.status == "in_progress"), None)
    return current or (page.unfinished[0] if page.unfinished else None)


def stop_point(page: Settlement) -> tuple[tuple[str, ...], int, float]:
    """(the phases shown, the index of the one it stopped in, how far into it) for the stopped run's line.
    分派 shows only for a crew. The phase is the stopped objective's own (a run without a task list), else the
    furthest its works reached, else 建模·生成 once anything changed, else 分派 for a crew or 分析."""
    phases = tuple(phase for phase in PHASES if phase != "dispatch" or page.heroes > 1)
    current = stopped_at(page)
    if current is not None and current.phase in phases:
        phase = current.phase
    else:
        reached = max((mark.phase for mark in page.marks), default=-1)
        phase = ("finish" if reached >= 2 else "build" if reached == 1 or page.works or page.done or page.steps
                 else "dispatch" if "dispatch" in phases else "analyze")
    share = .5
    if phase == "build" and page.total:
        share = max(.12, min(.88, (page.done + .5) / page.total))
    return phases, phases.index(phase), share


def contributions(steps: Iterable[JournalStep], name_of: Callable[[str, dict | None], str]) -> tuple[Contribution, ...]:
    """Each hero's scene changes, most first (a tie keeps who came first); none with fewer than two heroes.
    ``name_of(actor, speaker)`` gives the hero's shown name."""
    counts: dict[str, int] = {}
    speakers: dict[str, dict] = {}
    for step in scene_steps(steps):
        if not step.actor:
            continue
        counts[step.actor] = counts.get(step.actor, 0) + 1
        if step.speaker:
            speakers[step.actor] = step.speaker
    if len(counts) < 2:
        return ()
    order = sorted(counts, key=lambda actor: -counts[actor])
    return tuple(Contribution(actor, name_of(actor, speakers.get(actor)) or actor, counts[actor])
                 for actor in order[:MAX_HEROES])


def build(end: RunEnd, stats: Stats, state: QuestState | None, steps: tuple[JournalStep, ...], *,
          loot: Iterable[str] = (), loot_total: int = 0, heroes: int = 0, mvp_name: str = "",
          name_of: Callable[[str, dict | None], str] = lambda actor, speaker: "", task: int = -1, key: str = "",
          at: float = 0., marks: tuple[LootMark, ...] = ()) -> Settlement:
    title = end.title or (state.title if state is not None else "")
    names = tuple(loot)[:MAX_LOOT_NAMES]
    return Settlement(end.session_id, finish_variant(end.status), " ".join(title.split())[:_TEXT], end.demo,
                      max(end.heroes, heroes), stats.seconds, stats.faster, stats.works, stats.steps, mvp_name,
                      objective_rows(state, steps), contributions(steps, name_of), names,
                      max(len(names), loot_total), task, key, at,
                      "" if finish_variant(end.status) == "done" else (end.reason or end_reason(end.status)),
                      tuple(marks)[:len(names)], getattr(end, "provider", "") or "")


def end_reason(status: str, pause: str = "", verification: str = "") -> str:
    """Why a run with ``status`` stopped: its pause checkpoint's reason first, then its status; "" when it
    finished. ``verification`` is the squad's display status ("needs_attention": its own check failed)."""
    status = str(status or "")
    if finish_variant(status) == "done":
        return ""
    if status == "cancelled":
        return "cancelled"
    if pause in _PAUSES:
        return pause
    if status == "interrupted":
        return "interrupted"
    if status == "error":
        return "error"
    if verification == "needs_attention":
        return "verify"
    return "unfinished"


def _reason(value: str | None) -> str:
    return value if value in REASONS else ""


def _items(value: list | None, limit: int) -> list[dict]:
    return [item for item in value[:limit] if isinstance(item, dict)] if isinstance(value, list) else []


def _text(value: str | None, limit: int = _TEXT) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _status(value: str | None) -> str:
    return value if value in ("pending", "in_progress", "completed", "cancelled", "unconfirmed") else "pending"


def _phase(value: str | None) -> str:
    return value if value in PHASES else ""


def _number(value: float | None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        return 0.
    return max(0., float(value))


def _count(value: int | None) -> int:
    return max(0, value) if type(value) is int else 0


def _index(value: int | None) -> int:
    return value if type(value) is int and value >= 0 else -1


__all__ = ["Contribution", "LIMIT", "LootMark", "ObjectiveRow", "PHASES", "REASON_WORDS", "REASONS", "Settlement", "build", "contributions", "end_reason",
           "loot_marks", "objective_rows", "phase_at", "stop_point", "stopped_at"]
