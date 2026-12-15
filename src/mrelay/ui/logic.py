"""Reads the JSONL logs into display rows. No bpy."""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.ops import Operation

TAIL_BYTES = 256 * 1024


@dataclass(frozen=True)
class Row:
    time: str
    title: str
    target: str
    state: str
    detail: str
    ok: bool
    key: str = ""


def tail(path: Path, limit: int = 200, whole: bool = False) -> list[dict]:
    """Newest first. Skips lines that are not complete JSON objects."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(0 if whole else max(0, size - TAIL_BYTES))
            data = stream.read()
    except OSError:
        return []
    lines = data.decode("utf-8", "replace").splitlines()
    if not whole and size > TAIL_BYTES and lines:
        lines = lines[1:]
    out = []
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append(record)
            if len(out) >= limit:
                break
    return out


class Cache:
    """Re-reads a log only when its size or mtime changes; safe to call from draw()."""

    def __init__(self, limit: int = 200):
        self.limit = limit
        self._seen: dict[tuple[Path, bool], tuple[tuple[int, int], list[dict]]] = {}

    def clear(self):
        self._seen.clear()

    def get(self, path: Path, full: bool = False) -> list[dict]:
        """Newest first; with full=True the whole file in written order."""
        try:
            st = path.stat()
        except OSError:
            self._seen.pop((path, full), None)
            return []
        key = (st.st_size, st.st_mtime_ns)
        hit = self._seen.get((path, full))
        if hit and hit[0] == key:
            return hit[1]
        records = tail(path, 10**9, whole=True)[::-1] if full else tail(path, self.limit)
        self._seen[(path, full)] = (key, records)
        return records


def clock(ts: str) -> tuple[str, str]:
    """(HH:MM:SS local, full local timestamp) from an audit ISO timestamp."""
    try:
        moment = datetime.datetime.fromisoformat(ts).astimezone()
    except (TypeError, ValueError):
        return "--:--:--", str(ts or "")
    return moment.strftime("%H:%M:%S"), moment.strftime("%Y-%m-%d %H:%M:%S")


def egress_row(r: dict) -> Row:
    short, full = clock(r.get("ts", ""))
    host = str(r.get("host") or "?")
    target = f"{host}:{r['port']}" if r.get("port") else host
    allowed = r.get("decision") == "allowed" and not r.get("error")
    parts = [full, f"{r.get('method', '')} {target}{r.get('path', '')}".strip()]
    if r.get("status") is not None:
        parts.append(f"HTTP {r['status']}")
    parts.append(f"发出 {r.get('bytes_out', 0)} 字节")
    if r.get("bytes_in") is not None:
        parts.append(f"收到 {r['bytes_in']} 字节")
    if r.get("reason"):
        parts.append(f"原因：{r['reason']}")
    if r.get("error"):
        parts.append(f"错误：{r['error']}")
    state = "已拒绝" if r.get("decision") == "denied" else ("出错" if r.get("error") else "已放行")
    return Row(short, str(r.get("feature", "")), target, state, " · ".join(parts), allowed)


def process_row(r: dict) -> Row:
    short, full = clock(r.get("ts", ""))
    program = Path(str(r.get("program", ""))).name or "?"
    allowed = r.get("decision") == "allowed"
    parts = [full, str(r.get("program", ""))]
    if r.get("pid") is not None:
        parts.append(f"PID {r['pid']}")
    if r.get("env_keys"):
        parts.append("环境变量：" + ", ".join(r["env_keys"]))
    if r.get("reason"):
        parts.append(f"原因：{r['reason']}")
    return Row(
        short,
        str(r.get("feature", "")),
        program,
        "已启动" if allowed else "已拒绝",
        " · ".join(parts),
        allowed,
    )


def run_row(r: dict, labels: dict[str, str]) -> Row:
    short, full = clock(r.get("ts", ""))
    op = str(r.get("op", ""))
    ok = bool(r.get("ok"))
    actor = {"human": "人工", "agent": "Agent", "mcp": "MCP", "schedule": "定时"}.get(r.get("actor"), "")
    message = str(r.get("message", ""))
    return Row(
        short,
        labels.get(op, op),
        actor,
        "完成" if ok else "失败",
        " · ".join(p for p in (full, op, message) if p),
        ok,
    )


def last_result(records: list[dict], ids: frozenset[str] | set[str]) -> dict | None:
    return next((r for r in records if r.get("op") in ids), None)


def _derive():
    try:
        from ..agent.logic import derive
    except ImportError:
        return None
    return derive


def plan_view(plan) -> dict:
    """Maps M3's PlanState to what the panel shows."""
    if plan.status == "proposed":
        state = "review"
    elif plan.status == "approved":
        state = ("human" if plan.owner == "human" else "paused") if plan.paused else "running"
    else:
        state = plan.status
    steps = []
    for i, step in enumerate(plan.steps):
        if i < plan.cursor:
            status = "done"
        elif i == plan.cursor and plan.status == "failed":
            status = "failed"
        elif i == plan.cursor and state == "running":
            status = "running"
        else:
            status = "pending"
        steps.append({"op": step.get("op", ""), "status": status})
    return {"plan_id": plan.id, "title": plan.title, "state": state, "steps": steps}


def latest_plan(records: list[dict], derive=None) -> dict | None:
    """records in written order."""
    derive = derive or _derive()
    if derive is None:
        return None
    try:
        plans = derive(records)
    except (KeyError, TypeError, ValueError):
        return None
    return plan_view(list(plans.values())[-1]) if plans else None


def jobs(root: Path) -> list[dict]:
    try:
        from ..project.logic import list_jobs
    except ImportError:
        return []
    try:
        return list_jobs(root)
    except (OSError, ValueError, KeyError):
        return []


def job_row(job: dict) -> Row:
    short, full = clock(job.get("created", ""))
    title = (
        job.get("prompt") or job.get("name") or Path(str(job.get("result") or "")).name or str(job.get("id"))
    )
    status = str(job.get("status", ""))
    state = {
        "queued": "待执行",
        "submitting": "提交中",
        "remote": "云端处理中",
        "running": "运行中",
        "done": "已完成",
        "failed": "失败",
        "uncertain": "待核对",
    }.get(status, status)
    detail = " · ".join(
        p for p in (full, str(job.get("id", "")), job.get("error") or job.get("result") or "") if p
    )
    return Row(short, str(title), state, state, detail, status == "done", str(job.get("id", "")))


# M3 list functions, read-only; empty until the module lands.
def sessions(root: Path) -> list[dict]:
    try:
        from ..conversation.logic import list_sessions
    except ImportError:
        return []
    return list_sessions(root)


def schedules(root: Path) -> list[dict]:
    try:
        from ..scheduling.logic import list_schedules
    except ImportError:
        return []
    return list_schedules(root)


def skills() -> list[dict]:
    try:
        from ..agent.skills.logic import list_skills
    except ImportError:
        return []
    return list_skills()


def last_outputs(records: list[dict], ops: set[str] | frozenset[str]) -> dict | None:
    """Newest successful record of these ops, as {params, outputs}; records newest first."""
    for r in records:
        if r.get("op") in ops and r.get("ok"):
            return {"params": r.get("params") or {}, "outputs": r.get("outputs") or {}}
    return None


def latest_reply(records: list[dict]) -> str:
    for r in records:
        if r.get("op") == "conversation.send" and r.get("ok"):
            reply = (r.get("outputs") or {}).get("reply")
            if isinstance(reply, str):
                return reply
    return ""


def cards(root: Path) -> list[Row]:
    """Saved cards for the Agent panel's list: name as title, bound skill as target, text as detail."""
    from ..agent import cards as card_store

    try:
        rows = card_store.load(root)
    except (OSError, ValueError):
        return []
    return [
        Row(
            "",
            str(c.get("name", "")),
            str(c.get("skill") or "未绑定技能"),
            "",
            str(c.get("text", "")),
            True,
            c["id"],
        )
        for c in rows
    ]


CONTROL_PREFIXES = ("plan.", "skills.", "conversation.", "mcp.", "scheduling.", "cards.", "agent.")


def menu_ops(operations: Iterable[Operation]) -> list[Operation]:
    """Operations the object context menu can run as they are: no required parameter, nothing to pick
    (no paths), and no dialog when undo is off. Agent control surfaces stay out of the menu."""
    picked = [
        op
        for op in operations
        if not op.id.startswith(CONTROL_PREFIXES)
        and not any(p.required or p.kind == "path" for p in op.params)
        and (op.undo or not op.params)
    ]
    return sorted(picked, key=lambda op: op.id)


SELECTION_LISTED = 8


def selection_brief(items: Sequence[tuple[str, str]], active: str = "") -> str:
    """One line for the Agent dialog: the selected objects as name (type), then the active one."""
    if not items:
        return "当前没有选中物体"
    shown = "、".join(f"{name}（{kind}）" for name, kind in items[:SELECTION_LISTED])
    if len(items) > SELECTION_LISTED:
        shown += f" 等 {len(items)} 个"
    text = f"选中：{shown}"
    if active:
        text += f"；活动物体：{active}"
    return text


def client_config(python: str, script: str, project: str) -> str:
    """The MCP entry a client such as Claude Code reads: the stdio proxy pointed at this project."""
    config = {"mcpServers": {"mrelay": {"command": python, "args": [script, "--project", project]}}}
    return json.dumps(config, ensure_ascii=False, indent=2)
