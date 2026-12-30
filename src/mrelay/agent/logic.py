# SPDX-License-Identifier: GPL-3.0-only
# Plan rules follow the retired MRelay/automation/__init__.py; rebuilt on runs.jsonl.
"""Plans and approval, derived only from the runs log. No bpy here."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.ops import Registry, Result

PLAN_PREFIX = "plan."
TOOL_SCHEMA_VERSION = 1
MAX_STEPS = 32
_ID = re.compile(r"[0-9a-f]{32}")  # plan ids are os.urandom(16).hex()


@dataclass
class PlanState:
    id: str
    title: str
    steps: list[dict[str, Any]]
    status: str = "proposed"  # proposed | approved | rejected | failed | done | revised
    paused: bool = False
    owner: str = "agent"  # agent | human
    cursor: int = 0

    @property
    def runnable(self) -> bool:
        return (
            self.status == "approved"
            and not self.paused
            and self.owner == "agent"
            and self.cursor < len(self.steps)
        )

    def next_step(self) -> dict[str, Any] | None:
        return self.steps[self.cursor] if self.cursor < len(self.steps) else None


def parse_steps(steps_json: str) -> list[dict[str, Any]]:
    steps = json.loads(steps_json)
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"steps must be a list of 1 to {MAX_STEPS} items")
    for step in steps:
        if (
            not isinstance(step, Mapping)
            or set(step) - {"op", "params"}
            or not isinstance(step.get("op"), str)
        ):
            raise ValueError("each step needs an 'op' and optional 'params'")
        if not isinstance(step.get("params", {}), Mapping):
            raise ValueError("step params must be an object")
    return [{"op": s["op"], "params": dict(s.get("params", {}))} for s in steps]


def agent_op_ids(registry: Registry) -> list[str]:
    return [tool["name"] for tool in registry.tool_schemas()]


def check_steps(registry: Registry, steps: list[dict[str, Any]]) -> None:
    """Every step must be an agent-visible operation (never a plan operation) with valid parameters."""
    allowed = set(agent_op_ids(registry))
    for step in steps:
        if step["op"] not in allowed or step["op"].startswith(PLAN_PREFIX):
            raise PermissionError(f"{step['op']} is not an agent operation")
        registry.get(step["op"]).validate(step["params"])


def derive(records: Iterable[Mapping[str, Any]]) -> dict[str, PlanState]:
    """Replay plan operations in order. Only successful records change state, except a failed run_next."""
    plans: dict[str, PlanState] = {}
    for record in records:
        op = record.get("op", "")
        if not op.startswith(PLAN_PREFIX):
            continue
        params = record.get("params") or {}
        outputs = record.get("outputs") or {}
        ok = record.get("ok") is True
        if op == "plan.propose":
            if ok and isinstance(outputs.get("plan_id"), str):
                plans[outputs["plan_id"]] = PlanState(
                    outputs["plan_id"], params.get("title", ""), parse_steps(params["steps_json"])
                )
            continue
        plan = plans.get(params.get("plan_id", ""))
        if plan is None:
            continue
        if op == "plan.run_next":
            if ok:
                plan.cursor += 1
                if plan.cursor == len(plan.steps):
                    plan.status = "done"
            elif outputs.get("failed"):
                plan.status = "failed"
        elif not ok:
            continue
        elif op == "plan.approve" and plan.status == "proposed":
            plan.status = "approved"
        elif op == "plan.reject" and plan.status == "proposed":
            plan.status = "rejected"
        elif op == "plan.revise":
            plan.status = "revised"
        elif op == "plan.pause":
            plan.paused = True
        elif op == "plan.resume" and plan.owner == "agent":
            plan.paused = False
        elif op == "plan.takeover":
            plan.owner, plan.paused = "human", True
    return plans


def view(plan: PlanState) -> dict[str, Any]:
    """The plan view the UI draws; every plan.* result carries it in its outputs."""
    steps = []
    for index, step in enumerate(plan.steps):
        if index < plan.cursor:
            status = "done"
        elif index == plan.cursor and plan.status == "failed":
            status = "failed"
        elif index == plan.cursor and plan.runnable:
            status = "next"
        else:
            status = "pending"
        note = ", ".join(f"{k}={v}" for k, v in sorted(step["params"].items()))[:120]
        steps.append({"op": step["op"], "note": note, "status": status})
    return {
        "plan_id": plan.id,
        "state": "paused" if plan.paused else plan.status,
        "brief": plan.title,
        "steps": steps,
    }


def views(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """All plans, newest first. Read-only, for the UI."""
    return [view(plan) for plan in reversed(list(derive(records).values()))]


def replay(records: Iterable[Mapping[str, Any]], plan_id: str) -> list[dict[str, Any]]:
    """The successful run_next records of one plan, in the order they happened."""
    return [
        dict(r)
        for r in records
        if r.get("op") == "plan.run_next"
        and r.get("ok") is True
        and (r.get("params") or {}).get("plan_id") == plan_id
    ]


def agent_invoke(
    registry: Registry,
    ident: str,
    raw: Mapping[str, Any],
    context: Any,
    *,
    log_path: Path | None,
    project_root: Path | None,
) -> Result:
    """The only path the Agent uses to run an operation: refuse anything outside the agent tool list.
    Path parameters are confined to project_root by the registry."""
    if ident not in set(agent_op_ids(registry)):
        return Result(False, f"{ident} is not an agent operation")
    return registry.invoke(ident, raw, context, actor="agent", log_path=log_path, project_root=project_root)


def export_tool_schemas(registry: Registry, path: Path) -> None:
    """Write the agent tool list for the MCP server, which runs outside Blender. Atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": TOOL_SCHEMA_VERSION, "tools": registry.tool_schemas()}
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")  # two Blenders may start at the same time
    tmp.write_text(text, encoding="utf-8")
    try:
        for wait in (0.05, 0.1, 0.2, 0.4, None):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: another process has the file open right now
                if wait is None:
                    raise
                time.sleep(wait)
    finally:
        tmp.unlink(missing_ok=True)


def new_plan_id() -> str:
    return os.urandom(16).hex()


def valid_plan_id(value: str) -> bool:
    return bool(_ID.fullmatch(value))
