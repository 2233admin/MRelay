# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/agent/runtime/subagent_coordinator.py
# Adapted for bounded local worker threads, without service/session dependencies.
"""Thread-pool coordinator for independent subagent tasks.

Each agent runs a zero-argument callable on a fixed pool; extra agents stay "queued".
Requester None is the host and may act on every agent. A requester ID may only act on
agents it spawned, directly or indirectly.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Coordinator", "SubagentResult"]

_FINAL_STATUSES = frozenset({"completed", "error", "cancelled"})


@dataclass(frozen=True)
class SubagentResult:
    agent_id: str
    task_name: str
    agent_name: str
    status: str
    result: str
    error: str
    tool_call_usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self):
        data = asdict(self)
        data.update(data.pop("tool_call_usage"))
        return data


@dataclass(eq=False)
class _Agent:
    agent_id: str
    task_name: str
    agent_name: str
    parent: str | None
    status: str = "queued"
    result: Any = None
    error: str = ""
    exc: BaseException | None = None
    cancel_requested: bool = False
    future: Future | None = None
    children: list[_Agent] = field(default_factory=list)
    backlog: deque = field(default_factory=deque)


class Coordinator:
    """Runs agents on up to ``max_workers`` threads.

    ``wait`` yields ``(agent_id, result)`` as each agent finishes. ``send`` queues a
    follow-up after the agent's current task, or restarts a finished agent; follow-ups
    queued behind a task are dropped if it fails or is cancelled. ``cancel`` drops queued
    work and marks running work cancelled across the subtree. A running callable cannot
    be interrupted, so its value is kept when it returns. Leaving the ``with`` block waits
    for all work; an exception there cancels everything first.
    """

    def __init__(self, max_workers: int = 4):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="subagent")
        self._cond = threading.Condition()
        self._agents: dict[str, _Agent] = {}

    def __enter__(self) -> Coordinator:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        with self._cond:
            if exc_type is not None:
                for agent in self._agents.values():
                    if agent.parent is None:
                        self._stop(agent)
            while any(agent.status not in _FINAL_STATUSES for agent in self._agents.values()):
                self._cond.wait()
        self._pool.shutdown(wait=True)

    def spawn(self, agent_id: str, task_name: str, fn: Callable[[], Any], *,
              parent: str | None = None, agent_name: str = "default") -> SubagentResult:
        """Start ``fn`` as ``agent_id``. ``parent`` is the spawning agent's ID; None is the host."""
        agent_id = str(agent_id).strip()
        if not agent_id:
            raise ValueError("agent_id cannot be empty")
        if not callable(fn):
            raise TypeError("fn must be a zero-argument callable")
        with self._cond:
            if agent_id in self._agents:
                raise ValueError(f"Duplicate subagent: {agent_id}")
            owner = None if parent is None else self._lookup(parent)
            agent = _Agent(agent_id, task_name.strip() or agent_id, agent_name,
                           None if owner is None else owner.agent_id)
            self._launch(agent, fn)
            self._agents[agent_id] = agent
            if owner is not None:
                owner.children.append(agent)
            return self._snapshot(agent)

    def status(self, agent_id: str, *, requester: str | None = None) -> SubagentResult:
        with self._cond:
            return self._snapshot(self._lookup(agent_id, requester))

    def list(self, requester: str | None = None, *, recursive: bool = False) -> list[SubagentResult]:
        """Direct agents of ``requester`` (top-level agents for the host), or all descendants."""
        with self._cond:
            return [self._snapshot(agent) for agent in self._family(requester, recursive)]

    def send(self, agent_id: str, fn: Callable[[], Any], *,
             requester: str | None = None) -> SubagentResult:
        """Give a descendant another zero-argument task. A running or queued agent runs it next."""
        if not callable(fn):
            raise TypeError("fn must be a zero-argument callable")
        with self._cond:
            agent = self._lookup(agent_id, requester)
            if agent.cancel_requested:
                raise ValueError(f"Subagent {agent.agent_id} is being cancelled")
            if agent.status in ("queued", "running"):
                agent.backlog.append(fn)
            else:
                self._launch(agent, fn)
            return self._snapshot(agent)

    def cancel(self, agent_id: str, *, requester: str | None = None) -> bool:
        """Stop an agent and everything it spawned. True if any queued or running task got the stop."""
        with self._cond:
            return self._stop(self._lookup(agent_id, requester))

    def wait(self, agent_ids: list[str] | None = None, *, requester: str | None = None,
             timeout: float | None = None) -> Iterator[tuple[str, Any]]:
        """Yield ``(agent_id, result)`` as agents finish. None waits for every visible agent.

        If an agent raised, its exception is re-raised here and the unfinished agents in this
        wait are cancelled. A timeout raises TimeoutError and cancels nothing.
        """
        if isinstance(agent_ids, str):
            raise TypeError("agent_ids must be a list of agent IDs")
        with self._cond:
            if agent_ids is None:
                ids = [agent.agent_id for agent in self._family(requester, recursive=True)]
            else:
                ids = [self._lookup(agent_id, requester).agent_id for agent_id in agent_ids]
        return self._collect(list(dict.fromkeys(ids)), timeout)

    def _collect(self, pending: list[str], timeout: float | None) -> Iterator[tuple[str, Any]]:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while pending:
            with self._cond:
                done = self._done(pending)
                while not done:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(f"Subagents still running: {', '.join(pending)}")
                    self._cond.wait(remaining)
                    done = self._done(pending)
                outcomes = [(agent_id, self._agents[agent_id].exc, self._agents[agent_id].result)
                            for agent_id in done]
                pending = [agent_id for agent_id in pending if agent_id not in done]
            for agent_id, exc, result in outcomes:
                if exc is not None:
                    with self._cond:
                        for waiting_id in pending:
                            self._stop(self._agents[waiting_id])
                    raise exc
                yield agent_id, result

    def _done(self, agent_ids: list[str]) -> list[str]:
        return [agent_id for agent_id in agent_ids if self._agents[agent_id].status in _FINAL_STATUSES]

    def _lookup(self, agent_id: str, requester: str | None = None) -> _Agent:
        agent = self._agents.get(str(agent_id).strip())
        if agent is None:
            raise ValueError(f"Unknown subagent: {agent_id}")
        if requester is not None:
            owner = agent.parent
            while owner is not None and owner != requester:
                owner = self._agents[owner].parent
            if owner is None:
                raise ValueError(f"Subagent {agent.agent_id} is not a descendant of {requester}")
        return agent

    def _family(self, requester: str | None, recursive: bool) -> list[_Agent]:
        if requester is None:
            found = [agent for agent in self._agents.values() if agent.parent is None]
        else:
            found = list(self._lookup(requester).children)
        index = 0
        while recursive and index < len(found):
            found.extend(found[index].children)
            index += 1
        return found

    @staticmethod
    def _snapshot(agent: _Agent) -> SubagentResult:
        return SubagentResult(agent.agent_id, agent.task_name, agent.agent_name,
                              agent.status, agent.result, agent.error)

    def _launch(self, agent: _Agent, fn: Callable[[], Any]) -> None:
        """Queue ``fn`` for ``agent``. Caller holds the lock; nothing changes if the pool rejects it."""
        agent.future = self._pool.submit(self._run, agent, fn)
        agent.status = "queued"
        agent.result = None
        agent.error = ""
        agent.exc = None
        agent.cancel_requested = False

    def _run(self, agent: _Agent, fn: Callable[[], Any]) -> None:
        with self._cond:
            if agent.cancel_requested:
                self._finish(agent, "cancelled")
                return
            agent.status = "running"
        try:
            value = fn()
        except BaseException as exc:
            with self._cond:
                message = f"{type(exc).__name__}: {exc}"
                if agent.cancel_requested:
                    self._finish(agent, "cancelled", error=message)
                else:
                    self._finish(agent, "error", error=message, exc=exc)
            return
        with self._cond:
            if agent.backlog and not agent.cancel_requested:
                self._launch(agent, agent.backlog.popleft())
            else:
                self._finish(agent, "cancelled" if agent.cancel_requested else "completed", result=value)

    def _stop(self, agent: _Agent) -> bool:
        """Caller holds the lock. Stops ``agent`` and its descendants."""
        accepted = False
        if agent.status in ("queued", "running"):
            accepted = True
            agent.cancel_requested = True
            if agent.future is not None and agent.future.cancel():
                self._finish(agent, "cancelled")
        for child in agent.children:
            accepted = self._stop(child) or accepted
        return accepted

    def _finish(self, agent: _Agent, status: str, *, result: Any = None, error: str = "",
                exc: BaseException | None = None) -> None:
        agent.status, agent.result, agent.error, agent.exc = status, result, error, exc
        agent.backlog.clear()
        self._cond.notify_all()

