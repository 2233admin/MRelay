"""任务追踪: the running task's objectives, live, for the tracker card, the finish page and the chat.

Objectives come from the conversation's task list (the Agent's ``todo_write``, or an external agent's plan); a
squad's run without one lists the lead's split (核对场景, each hero's share, 验收) as soon as it is made; any other
run is tracked by its phases (分析 / 分派 / 建模·生成 / 收尾). Heroes and generations hang under the objective they work on.
Nothing here touches Blender: the runtime and the drawing code read ``QUEST``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
import threading
import time

from ...core.generation_placeholders import PLACEHOLDERS, Placeholders
from .crew import CREW, Crew
from .run_progress import PHASES, PROGRESS, RunProgress

# Objective statuses, as the task list names them. "unconfirmed": an external agent ended its turn with the item
# unchecked; it may be done or not, and stays unfinished until the user says.
STATUSES = ("pending", "in_progress", "completed", "cancelled", "unconfirmed")
# Statuses of work still to do.
OPEN = ("pending", "in_progress", "unconfirmed")
# Statuses an objective does not leave by itself.
TERMINAL = ("completed", "cancelled")
# Readers refresh the phases and workers at most this often (seconds).
REFRESH_EVERY = .25
# Finished runs kept readable (the finish page, the chat card) before the oldest is dropped.
KEEP_FINISHED = 24
# Objective ids of a run without a task list: "phase:analyze", ...
PHASE_PREFIX = "phase:"
# Objective ids of a crew's run without a task list: one per hero's share, "share:<actor>" (its text is the share).
SHARE_PREFIX = "share:"
# A hero's crew status as its share's objective status (stopped, failed or undone: left unfinished).
SHARE_STATUS = {"thinking": "in_progress", "done": "completed"}
# A squad's own steps around the shares: the reviewer checks the scene first and the result last.
CHECK_ID = SHARE_PREFIX + "check"
REVIEW_ID = SHARE_PREFIX + "review"


@dataclass(frozen=True)
class Worker:
    """A hero (or a generation) working on an objective: "莱娅 · 修改场景", "生成 · 台灯 42%"."""

    actor: str
    name: str
    detail: str = ""
    # 0..1 for a generation in progress, -1 otherwise.
    progress: float = -1.
    # "hero" (a crew member), "generation" (a generating placeholder) or "build" (a build placeholder).
    kind: str = "hero"
    # The hero's crew status ("thinking", "done", ...) or the placeholder's stage.
    status: str = ""
    # The hero's portrait (a speaker avatar path), "" for none.
    avatar: str = ""
    # Scene objects it made so far, by the names Blender gave them (a click on its objective selects them).
    objects: tuple[str, ...] = ()


@dataclass(frozen=True)
class Objective:
    id: str
    text: str
    status: str
    # Monotonic seconds when it started / finished (0 when not yet).
    started: float = 0.
    ended: float = 0.
    workers: tuple[Worker, ...] = ()
    # True for an objective made from a phase because the run has no task list.
    from_phase: bool = False
    # True for a hero's share of a crew's run without a task list (its text is what the share makes).
    from_share: bool = False
    # Who does it ("Vera", "Hertz"), "" when nobody in particular.
    owner: str = ""

    @property
    def seconds(self) -> float:
        """How long it took (0 until it is finished)."""
        return max(0., self.ended - self.started) if self.ended and self.started else 0.

    @property
    def phase(self) -> str:
        """The phase ("analyze", "dispatch", "build", "finish") of an objective made from one, else "".
        Its ``text`` is that key too: the drawing code shows the phase word."""
        return self.id[len(PHASE_PREFIX):] if self.from_phase else ""

    @property
    def objects(self) -> tuple[str, ...]:
        """The scene objects its workers made, each once."""
        return tuple(dict.fromkeys(name for worker in self.workers for name in worker.objects))


@dataclass(frozen=True)
class QuestState:
    session_id: str
    title: str
    objectives: tuple[Objective, ...]
    started: float
    demo: bool = False
    # Set once the run ended: "completed", "cancelled", "error", ...
    ended_status: str = ""
    ended: float = 0.
    heroes: tuple[str, ...] = field(default=())
    # The run's phase as ``run_progress`` last said ("analyze", ...).
    phase: str = ""
    # Why it stopped (``settlement.REASONS``), "" while it runs or once it finished.
    ended_reason: str = ""

    @property
    def done(self) -> int:
        return sum(1 for item in self.objectives if item.status == "completed")

    @property
    def total(self) -> int:
        return sum(1 for item in self.objectives if item.status != "cancelled")

    @property
    def unfinished(self) -> tuple[Objective, ...]:
        return tuple(item for item in self.objectives if item.status in OPEN)

    @property
    def live(self) -> bool:
        """The run still works."""
        return not self.ended_status

    @property
    def from_phase(self) -> bool:
        """Its objectives are the run's phases (it has no task list)."""
        return bool(self.objectives) and all(item.from_phase for item in self.objectives)

    @property
    def current(self) -> Objective | None:
        """The objective in progress, else the next one to do."""
        return next((item for item in self.objectives if item.status == "in_progress"),
                    next((item for item in self.objectives if item.status == "pending"), None))

    def objective(self, identifier: str) -> Objective | None:
        return next((item for item in self.objectives if item.id == identifier), None)


# The live record behind each QuestState ----------------------------------------------------------------------------
@dataclass
class _Item:
    id: str
    text: str
    status: str = "pending"
    started: float = 0.
    ended: float = 0.
    owner: str = ""


@dataclass
class _Run:
    session_id: str
    title: str
    demo: bool
    started: float
    # The task list's objectives by id, in list order.
    items: dict[str, _Item] = field(default_factory=dict)
    # Items already completed or cancelled when the run started (an earlier run's list): hidden until they change.
    carried: dict[str, str] = field(default_factory=dict)
    # The phases' objectives (a run without a task list), by phase.
    phases: dict[str, _Item] = field(default_factory=dict)
    # A crew's run without a task list: each hero's share as an objective, by id ("share:<actor>").
    shares: dict[str, _Item] = field(default_factory=dict)
    phase: str = "analyze"
    workers: dict[str, tuple[Worker, ...]] = field(default_factory=dict)
    heroes: tuple[str, ...] = ()
    ended_status: str = ""
    ended_reason: str = ""
    ended: float = 0.


def _squash(text: str) -> str:
    return "".join(str(text).split()).lower()


def _todo_rows(todos: Iterable[Mapping[str, str]]) -> list[tuple[str, str, str]]:
    """(id, text, status) of each task-list item, in order; items without an id are skipped."""
    rows = []
    for item in todos:
        if not isinstance(item, Mapping):
            continue
        identifier = str(item.get("id", "") or "").strip()
        if not identifier:
            continue
        status = str(item.get("status", "") or "pending")
        rows.append((identifier, " ".join(str(item.get("content", "") or "").split()),
                     status if status in STATUSES else "pending"))
    return rows


def _set_status(item: _Item, status: str, now: float, fallback_start: float) -> bool:
    """Move ``item`` to ``status`` and note when it started and ended; True when the status changed."""
    if status == item.status:
        return False
    if status == "in_progress":
        item.started = item.started or now
        item.ended = 0.
    elif status == "unconfirmed":
        pass
    elif status in TERMINAL:
        # A step marked done without being started first began when the previous one ended.
        item.started = item.started or min(fallback_start, now)
        item.ended = now
    else:
        item.started = item.ended = 0.
    item.status = status
    return True


class Quests:
    """Every tracked run's objectives and workers; written by the runtime from any thread, read by drawing code."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, *, crew: Crew = CREW,
                 placeholders: Placeholders = PLACEHOLDERS,
                 progress: Callable[[str], RunProgress | None] = PROGRESS.current) -> None:
        self._clock = clock
        self._crew = crew
        self._placeholders = placeholders
        self._progress = progress
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}
        self._refreshed = float("-inf")
        self._revision = 0

    @property
    def revision(self) -> int:
        """Grows whenever an objective, a phase or a worker changes."""
        return self._revision

    # The runtime -------------------------------------------------------------------------------------------------
    def run_started(self, session_id: str, now: float, *, title: str = "", demo: bool = False,
                    todos: Iterable[Mapping[str, str]] = ()) -> QuestState | None:
        """A run starts; ``todos`` is the conversation's task list as it stands. An unfinished list carries on (the
        run resumes it); a finished one is an earlier task's and stays hidden until the Agent changes it."""
        if not session_id:
            return None
        run = _Run(session_id, " ".join(str(title or "").split()), bool(demo), now)
        rows = _todo_rows(tuple(todos))
        if any(status not in TERMINAL for _, _, status in rows):
            for identifier, text, status in rows:
                item = run.items[identifier] = _Item(identifier, text, status)
                if status == "in_progress":
                    item.started = now
        else:
            run.carried = {identifier: status for identifier, _, status in rows}
        run.phases = {"analyze": _Item(PHASE_PREFIX + "analyze", "analyze", "in_progress", now),
                      "build": _Item(PHASE_PREFIX + "build", "build"),
                      "finish": _Item(PHASE_PREFIX + "finish", "finish")}
        with self._lock:
            self._runs.pop(session_id, None)
            self._runs[session_id] = run
            self._trim()
            self._revision += 1
            return self._snapshot(run)

    def todos_changed(self, session_id: str, todos: Iterable[Mapping[str, str]], now: float | None = None) -> None:
        """The Agent wrote its task list (``todo_write``): merge it by id and note each status change's time."""
        rows = _todo_rows(tuple(todos))
        now = self._clock() if now is None else now
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.ended_status:
                return
            changed = False
            fallback = max((item.ended for item in run.items.values()), default=0.) or run.started
            listed: dict[str, _Item] = {}
            for identifier, text, status in rows:
                if identifier not in run.items and run.carried.get(identifier) == status:
                    continue
                run.carried.pop(identifier, None)
                item = run.items.get(identifier)
                if item is None:
                    item = _Item(identifier, text)
                    changed = True
                    if status in TERMINAL:
                        # Added already done: it took no time of its own.
                        item.started = now
                if item.text != text:
                    item.text = text
                    changed = True
                changed |= _set_status(item, status, now, fallback)
                listed[identifier] = item
            # Items the list no longer names (a replaced list keeps only what is unfinished) stay, done ones first.
            kept = {key: item for key, item in run.items.items() if key not in listed}
            order = {**kept, **listed}
            if list(order) != list(run.items):
                changed = True
            run.items = order
            if changed:
                self._revision += 1

    def plan_squad(self, session_id: str, shares: Iterable[tuple[str, str, str]], *, reviewer: str = "",
                   check_text: str = "Check the scene", review_text: str = "Review",
                   now: float | None = None) -> None:
        """The lead split the work: ``shares`` are (actor, what it makes, hero name). They are the list right away
        (a task list the Agent writes still wins), with ``check_text`` (核对场景) first and ``review_text`` (验收)
        last when ``reviewer`` names the hero who checks."""
        now = self._clock() if now is None else now
        rows = [(SHARE_PREFIX + str(actor), " ".join(str(text or name or actor).split()), str(name or ""))
                for actor, text, name in shares if actor]
        if len(rows) < 2:
            return
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.ended_status:
                return
            if reviewer:
                rows = [(CHECK_ID, check_text, reviewer), *rows, (REVIEW_ID, review_text, reviewer)]
            kept = run.shares
            run.shares = {}
            for key, text, owner in rows:
                item = kept.get(key) or _Item(key, text)
                item.text, item.owner = text, owner
                run.shares[key] = item
            self._revision += 1

    def squad_step(self, session_id: str, step: str, status: str, now: float | None = None) -> None:
        """The reviewer's 核对场景 (``step`` "check") or 验收 ("review") moved to ``status``."""
        key = {"check": CHECK_ID, "review": REVIEW_ID}.get(step)
        now = self._clock() if now is None else now
        with self._lock:
            run = self._runs.get(session_id)
            item = run.shares.get(key) if run is not None and key else None
            if item is None or run.ended_status or status not in STATUSES:
                return
            if _set_status(item, status, now, run.started):
                self._revision += 1

    def run_finished(self, session_id: str, now: float, status: str, reason: str = "") -> QuestState | None:
        """The run ended: its last workers are noted and its state stays readable (the finish page, the chat card)
        until the conversation's next run or ``forget``."""
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.ended_status:
                return self._snapshot(run) if run is not None else None
        self._refresh_run(session_id, now)
        with self._lock:
            run = self._runs.get(session_id)
            if run is None:
                return None
            run.ended_status = str(status or "") or "completed"
            run.ended_reason = str(reason or "")
            run.ended = now
            # Heroes still thinking when the run ended are done with it (or stopped, when it did not complete).
            settled = "done" if run.ended_status == "completed" else "stopped"
            run.workers = {key: tuple(replace(worker, status=settled)
                                      if worker.kind == "hero" and worker.status == "thinking" else worker
                                      for worker in workers)
                           for key, workers in run.workers.items()}
            if run.ended_status == "completed" and not run.items:
                last = max((item.ended for item in run.phases.values()), default=0.) or run.started
                for item in (*run.phases.values(), *run.shares.values()):
                    _set_status(item, "completed", now, last)
            self._trim()
            self._revision += 1
            return self._snapshot(run)

    def forget(self, session_id: str) -> None:
        with self._lock:
            if self._runs.pop(session_id, None) is not None:
                self._revision += 1

    def reset(self) -> None:
        with self._lock:
            self._runs.clear()
            self._revision += 1

    # Readers -----------------------------------------------------------------------------------------------------
    def state(self, session_id: str) -> QuestState | None:
        """The run's objectives now, or as it ended; None for a conversation with no tracked run."""
        self._maybe_refresh()
        with self._lock:
            run = self._runs.get(session_id)
            return self._snapshot(run) if run is not None else None

    def running(self) -> tuple[QuestState, ...]:
        """The runs still working, oldest first."""
        self._maybe_refresh()
        with self._lock:
            return tuple(self._snapshot(run) for run in sorted(self._runs.values(), key=lambda run: run.started)
                         if not run.ended_status)

    def _maybe_refresh(self) -> None:
        now = self._clock()
        if now - self._refreshed >= REFRESH_EVERY:
            self._refreshed = now
            self.refresh(now)

    def refresh(self, now: float | None = None) -> None:
        """Move each live run's phases on and hang its heroes and generations under their objectives."""
        now = self._clock() if now is None else now
        with self._lock:
            sessions = tuple(key for key, run in self._runs.items() if not run.ended_status)
        for session_id in sessions:
            self._refresh_run(session_id, now)

    # Inside ------------------------------------------------------------------------------------------------------
    def _refresh_run(self, session_id: str, now: float) -> None:
        # Other buses are read outside this lock: they have their own.
        progress = self._progress(session_id)
        crew = self._crew.get(session_id)
        members = crew.members if crew is not None else ()
        actors = {member.actor for member in members}
        heroes = tuple(Worker(member.actor, member.name, member.label, -1., "hero", member.status,
                              str(member.speaker.get("avatar", "") or ""), tuple(sorted(member.made)))
                       for member in members)
        makings = tuple(Worker(item.actor, item.name, item.actor_name, max(0., min(1., item.progress)),
                               "build" if item.build else "generation", item.stage, "", tuple(item.placed))
                        for item in self._placeholders.all()
                        if item.working and (item.session_id == session_id or (item.actor and item.actor in actors)))
        with self._lock:
            run = self._runs.get(session_id)
            if run is None or run.ended_status:
                return
            changed = False
            if len(members) > 1 and "dispatch" not in run.phases:
                run.phases["dispatch"] = _Item(PHASE_PREFIX + "dispatch", "dispatch")
                changed = True
            if progress is not None:
                changed |= self._advance(run, progress.phase, now)
            # Heroes the dispatch plan seated carry their share's label: those shares are the list.
            if not run.items and len(members) > 1 and all(getattr(member, "label", "") for member in members):
                changed |= self._share_items(run, members, now)
            names = tuple(dict.fromkeys(run.heroes + tuple(member.name for member in members if member.name)))
            changed |= names != run.heroes
            run.heroes = names
            workers = self._assign(run, heroes, makings)
            changed |= workers != run.workers
            run.workers = workers
            if changed:
                self._revision += 1

    @staticmethod
    def _advance(run: _Run, phase: str, now: float) -> bool:
        """Move the phases on to ``phase`` (never back): the earlier ones are done."""
        if phase not in PHASES or PHASES.index(phase) <= PHASES.index(run.phase):
            return False
        if phase == "dispatch" and "dispatch" not in run.phases:
            run.phases["dispatch"] = _Item(PHASE_PREFIX + "dispatch", "dispatch")
        last = max((item.ended for item in run.phases.values()), default=0.) or run.started
        for key in PHASES[:PHASES.index(phase)]:
            item = run.phases.get(key)
            if item is not None and item.status != "completed":
                _set_status(item, "completed", now, last)
        _set_status(run.phases[phase], "in_progress", now, now)
        run.phase = phase
        return True

    @staticmethod
    def _share_items(run: _Run, members, now: float) -> bool:
        """A crew's run without a task list: each hero's share is an objective named by what it makes ("椅子 A"),
        in progress while the hero works and done when it is."""
        changed = False
        for member in members:
            key = SHARE_PREFIX + member.actor
            text = member.label or member.name or member.actor
            item = run.shares.get(key)
            if item is None:
                item = run.shares[key] = _Item(key, text, owner=member.name)
                review = run.shares.pop(REVIEW_ID, None)
                if review is not None:
                    run.shares[REVIEW_ID] = review
                changed = True
            elif item.text != text:
                item.text = text
                changed = True
            if member.name and item.owner != member.name:
                item.owner = member.name
                changed = True
            changed |= _set_status(item, SHARE_STATUS.get(member.status, "pending"), now, run.started)
        return changed

    @staticmethod
    def _objectives(run: _Run) -> list[_Item]:
        if run.items:
            return list(run.items.values())
        if run.shares:
            return list(run.shares.values())
        return [run.phases[key] for key in PHASES if key in run.phases]

    def _assign(self, run: _Run, heroes: tuple[Worker, ...],
                makings: tuple[Worker, ...]) -> dict[str, tuple[Worker, ...]]:
        """Each worker under the objective whose text names what it makes, else the one in progress."""
        items = self._objectives(run)
        if not items:
            return {}
        if not run.items:
            fallback = (run.phases.get("build") if not run.shares else None) or items[0]
        else:
            fallback = next((item for item in items if item.status == "in_progress"),
                            next((item for item in items if item.status == "pending"), None))
            if fallback is None:
                fallback = max(items, key=lambda item: item.ended)
        squashed = [(item, _squash(item.text)) for item in items]
        workers: dict[str, list[Worker]] = {}
        for worker in heroes + makings:
            label = _squash(worker.detail if worker.kind == "hero" else worker.name)
            target = next((item for item, text in squashed if len(label) >= 2 and label in text), fallback)
            workers.setdefault(target.id, []).append(worker)
        return {key: tuple(value) for key, value in workers.items()}

    def _snapshot(self, run: _Run) -> QuestState:
        from_phase = not run.items and not run.shares
        objectives = tuple(Objective(item.id, item.text, item.status, item.started, item.ended,
                                     run.workers.get(item.id, ()), from_phase, item.id.startswith(SHARE_PREFIX),
                                     item.owner)
                           for item in self._objectives(run))
        return QuestState(run.session_id, run.title, objectives, run.started, run.demo, run.ended_status, run.ended,
                          run.heroes, run.phase, run.ended_reason)

    def _trim(self) -> None:
        finished = sorted((run for run in self._runs.values() if run.ended_status), key=lambda run: run.ended)
        for run in finished[:max(0, len(finished) - KEEP_FINISHED)]:
            self._runs.pop(run.session_id, None)


def phase_progress(state: QuestState | None) -> tuple[Objective, ...]:
    """What the chat shows in place of a task list for a run with no ``todo_write`` list: its heroes' shares (a
    crew's run), else its phases once it built something (a demo, or a run whose phase moved past "analyze");
    () otherwise, so a plain answer shows none."""
    if state is None or not state.objectives:
        return ()
    if all(item.from_share for item in state.objectives):
        return state.objectives
    if not all(item.from_phase for item in state.objectives):
        return ()
    if not state.demo and state.phase in ("", "analyze"):
        return ()
    return state.objectives


QUEST = Quests()

__all__ = ["CHECK_ID", "KEEP_FINISHED", "OPEN", "Objective", "PHASE_PREFIX", "REVIEW_ID", "QUEST", "QuestState", "Quests", "REFRESH_EVERY", "SHARE_PREFIX", "STATUSES",
           "TERMINAL", "Worker", "phase_progress"]
