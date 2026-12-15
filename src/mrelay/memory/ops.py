# SPDX-License-Identifier: GPL-3.0-only
"""Memory operations. Model proposals are candidates; only a person approves them into memory."""

from __future__ import annotations

from ..agent import runtime as runtime_mod
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_KIND = Param("kind", "enum", "类别", choices=tuple(logic.KINDS), default="事实")
_TAGS = Param("tags", "str", "标签（逗号分隔）", default="")
_ENTRY = Param("entry", "str", "记忆编号", required=True)


def _rt():
    return runtime_mod.current()


def _add(ctx, v):
    entry = logic.add(_rt().project_root, v["content"], v["kind"], v["tags"])
    return Result(True, f"已保存记忆：{entry['content'][:20]}", {"entry": entry["id"]})


def _edit(ctx, v):
    entry = logic.edit(_rt().project_root, v["entry"], v["content"], v["kind"], v["tags"])
    return Result(True, "已更新记忆", {"entry": entry["id"]})


def _delete(ctx, v):
    entry = logic.delete(_rt().project_root, v["entry"])
    return Result(True, f"已删除记忆：{entry['content'][:20]}", {"entry": entry["id"]})


def _propose(ctx, v):
    added = logic.propose(_rt().project_root, v["entries_json"], v["source"])
    return Result(True, f"已提交 {len(added)} 条候选，等待人工批准", {"count": len(added)})


def _approve(ctx, v):
    entry = logic.approve(_rt().project_root, v["entry"])
    return Result(True, f"已批准记忆：{entry['content'][:20]}", {"entry": entry["id"]})


def _reject(ctx, v):
    entry = logic.reject(_rt().project_root, v["entry"])
    return Result(True, f"已拒绝候选：{entry['content'][:20]}", {"entry": entry["id"]})


def _export(ctx, v):
    target = logic.export(_rt().project_root)
    return Result(
        True, f"已导出记忆：{target.name}", {"path": target.relative_to(_rt().project_root).as_posix()}
    )


_OPS = [
    Operation(
        id="memory.add",
        label="新增记忆",
        description="人工保存一条项目记忆；之后的提问与规划会参考它",
        params=(Param("content", "str", "记忆内容", required=True), _KIND, _TAGS),
        run=_add,
        undo=False,
        agent=False,
    ),
    Operation(
        id="memory.edit",
        label="编辑记忆",
        description="修改一条已批准的项目记忆",
        params=(_ENTRY, Param("content", "str", "记忆内容", required=True), _KIND, _TAGS),
        run=_edit,
        undo=False,
        agent=False,
    ),
    Operation(
        id="memory.delete",
        label="删除记忆",
        description="删除一条已批准的项目记忆",
        params=(_ENTRY,),
        run=_delete,
        undo=False,
        agent=False,
    ),
    Operation(
        id="memory.propose",
        label="提议记忆",
        description="提交 1 到 8 条候选记忆（JSON 数组，每项含 content，可含 kind、tags）；仅进入待批准列表",
        params=(
            Param("entries_json", "str", "候选（JSON 数组）", required=True),
            Param("source", "str", "来源", default=""),
        ),
        run=_propose,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="memory.approve",
        label="批准记忆",
        description="人工批准一条候选，写入项目记忆",
        params=(_ENTRY,),
        run=_approve,
        undo=False,
        agent=False,
    ),
    Operation(
        id="memory.reject",
        label="拒绝候选",
        description="人工拒绝一条候选记忆",
        params=(_ENTRY,),
        run=_reject,
        undo=False,
        agent=False,
    ),
    Operation(
        id="memory.export",
        label="导出记忆",
        description="把已批准的项目记忆导出为 JSON 到 .mrelay/exports",
        run=_export,
        undo=False,
        agent=False,
        effect="writes_files",
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
