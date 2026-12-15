"""Local diagnostics for independent Agent sessions. Never log tool payloads or reports."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from .activity_records import activity_run_id
from .. import run_timeline

try:
    from ....logger import logger
except (ImportError, ValueError):  # Isolated runtime tests have no add-on logger.
    logger = None

if TYPE_CHECKING:
    from ..sessions import Session


_PRIVATE_LABEL = re.compile(
    r"[/\\:=@{}]|bearer|api[_ -]?key|password|secret|token|\bsk-|ghp_|[a-z0-9_-]{24,}",
    re.IGNORECASE,
)
_ERROR_TYPE = re.compile(r"\b[A-Za-z]\w{0,48}(?:Error|Exception|Timeout)\b", re.ASCII)
_ERROR_PREFIXES = {
    "max_tool_calls": "invalid_tool_limit",
    "Only the main Agent": "unauthorized_limit",
    "Subagent depth limit": "depth_limit",
    "Subagent prompt cannot": "empty_prompt",
    "Unknown subagent": "unknown_child",
    "Agent configuration": "agent_configuration",
    "Model configuration": "model_configuration",
    "Invalid tool arguments": "invalid_arguments",
    "Unknown parameter(s)": "invalid_arguments",
    "File does not exist": "file_not_found",
    "Not run: these arguments repeat": "folded_arguments",
}


def task_label(name: str, prompt: str) -> str:
    # A missing name falls back to the prompt in the UI. Never copy that fallback to logs.
    label = " ".join(name.split())
    if not label or label == " ".join(prompt.split()) or _PRIVATE_LABEL.search(label):
        return "[omitted]"
    return json.dumps(label[:48], ensure_ascii=False)


def error_type(text: str) -> str:
    if not text:
        return "none"
    for prefix, reason in _ERROR_PREFIXES.items():
        if text.startswith(prefix):
            return reason
    sample = text[:1024]
    match = _ERROR_TYPE.search(sample)
    if match:
        return match.group()
    if "timed out" in sample.lower() or "timeout" in sample.lower():
        return "timeout"
    if " must be " in sample or sample.endswith(" is required"):
        return "invalid_arguments"
    return "unspecified"


def run_id(session: Session) -> str:
    return session.delegation_run_id or activity_run_id(session)


def emit(session: Session, event: str, *, level: int = logging.INFO,
         **fields: str | int | float | bool | None) -> None:
    if logger is None:
        return
    context = f"root={session.root_session_id or session.id} run={run_id(session)}"
    if session.kind == "subagent":
        context += f" parent={session.parent_session_id} id={session.id} child_run={activity_run_id(session)}"
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.log(level, "[Agent] %s %s at=%s %s", event, context,
               datetime.now().isoformat(timespec="milliseconds"), " ".join(details.splitlines()))


def allowance(session: Session) -> dict[str, int | str | None]:
    if session.max_tool_calls is None:
        return {"max_calls": "unlimited"}
    return {"max_calls": session.max_tool_calls, "used": session.tool_calls_used,
            "remaining": session.remaining_tool_calls}


@dataclass
class DelegationSummary:
    """Owned by the parent across question pauses. A repeated wait updates the same child."""

    run: str
    available: bool = False
    attempts: int = 0
    spawned: int = 0
    failed: int = 0
    children: dict[str, str] = field(default_factory=dict)


def summary(session: Session) -> DelegationSummary:
    run = activity_run_id(session)
    if session.delegation_summary is None or session.delegation_summary.run != run:
        session.delegation_summary = DelegationSummary(run)
    return session.delegation_summary


def delegation_failed(session: Session, tool: str, error: str) -> None:
    if tool == "spawn_subagent":
        summary(session).failed += 1
    emit(session, "delegation_failed", level=logging.WARNING, tool=tool, reason=error_type(error))


def tool_finished(session: Session, name: str, status: str, elapsed: float, error: str = "") -> None:
    timeline = run_timeline.current()
    if timeline is None or timeline.kind != "subagent":
        return
    # The shared squad's temporary observation forks also use kind=subagent.
    # Only an independent worker owns a subagent timeline.
    calls = timeline.count("tool_attempts")
    timeline.count("tool_" + status)
    emit(session, "subagent_tool", level=logging.WARNING if status == "error" else logging.DEBUG,
         tool=name[:64], status=status, error=error_type(error), calls=calls,
         elapsed_ms=round(elapsed * 1000), **allowance(session))


def child_finished(session: Session, *, reason: str) -> None:
    timeline = run_timeline.current()
    counts = timeline.counts() if timeline is not None and timeline.kind == "subagent" else {}
    elapsed = (session.finished_at or 0) - (session.started_at or session.finished_at or 0)
    emit(session, "subagent_finished", level=logging.ERROR if session.run_status == "error" else logging.INFO,
         status=session.run_status, reason=reason, error=error_type(session.run_error),
         calls=counts.get("tool_attempts", 0), success=counts.get("tool_success", 0),
         errors=counts.get("tool_error", 0), cancelled=counts.get("tool_cancelled", 0),
         skipped=counts.get("tool_limit_skipped", 0), elapsed_ms=round(max(0, elapsed) * 1000),
         result_chars=len(session.final_result), **allowance(session))


def main_finished(session: Session, verification: str) -> None:
    timeline = run_timeline.current()
    if timeline is None:
        return
    stats = summary(session)
    counts = Counter(stats.children.values())
    event = "run_paused" if session.run_status == "waiting_for_user" else "run_finished"
    emit(session, event, status=session.run_status, team_size=timeline.team_size,
         spawn_tool_available=stats.available, spawn_attempts=stats.attempts, spawned=stats.spawned,
         spawn_failed=stats.failed, completed=counts["completed"], failed=counts["error"],
         incomplete=counts["incomplete"], cancelled=counts["cancelled"], interrupted=counts["interrupted"],
         pending=counts["running"], verification=verification)
