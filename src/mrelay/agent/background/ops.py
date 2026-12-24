# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/background_build_tools.py (start, status, land)
"""background.* operations. A build runs in its own background Blender, launched only through
core.procenv with the program registered there; the script is the fixed worker.py beside this file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import bpy

from ...blender import prefs
from ...core import procenv
from ...core.ops import REGISTRY, Operation, Param, Result, inside
from ..build import logic as build_logic
from . import logic

_JOBS: dict[str, dict[str, Any]] = {}
_WORKER = Path(__file__).with_name(logic.WORKER_NAME)
_JOB = Param("job", "str", "后台任务编号", required=True)


def _entry(job: str) -> dict[str, Any]:
    if not logic.valid_job(job) or job not in _JOBS:
        raise ValueError("没有这个后台任务")
    return _JOBS[job]


def _start_op(ctx, v: dict[str, Any]) -> Result:
    build_logic.parse_items(v["spec"])
    binary = bpy.app.binary_path
    if not binary:
        raise ValueError("当前 Blender 没有可执行文件路径，无法后台建造")
    root = prefs.project_root()
    job = logic.new_job()
    folder = inside(root / ".mrelay" / "background" / job, root)
    folder.mkdir(parents=True)
    spec, out = logic.paths(folder)
    spec.write_text(v["spec"], encoding="utf-8")
    command = logic.argv(binary, _WORKER, spec, out)
    proc = procenv.spawn(prefs.process_policy(), command, feature="background.build", cwd=folder, quiet=True)
    _JOBS[job] = {"proc": proc, "out": out, "landed": False}
    return Result(True, f"后台建造已开始（任务 {job}）", {"job": job, "pid": proc.pid})


def _status_op(ctx, v: dict[str, Any]) -> Result:
    entry = _entry(v["job"])
    code = entry["proc"].poll()
    current = logic.state(code, entry["out"].is_file())
    result = str(entry["out"]) if current == "done" else ""
    return Result(
        True, f"后台任务 {v['job']}：{current}", {"state": current, "returncode": code, "result": result}
    )


def _stop_op(ctx, v: dict[str, Any]) -> Result:
    entry = _entry(v["job"])
    code = procenv.stop(entry["proc"])
    return Result(True, f"后台任务 {v['job']} 已停止", {"returncode": code})


def _land_op(ctx, v: dict[str, Any]) -> Result:
    entry = _entry(v["job"])
    if entry["landed"]:
        raise ValueError("该任务已落地")
    if logic.state(entry["proc"].poll(), entry["out"].is_file()) != "done":
        raise ValueError("任务尚未完成")
    with bpy.data.libraries.load(str(entry["out"]), link=False) as (source, target):
        taken = [name for name in source.objects if name in bpy.data.objects]
        if taken:
            raise ValueError(f"已有同名物体：{', '.join(taken)}")
        target.objects = list(source.objects)
    landed = [obj.name for obj in target.objects if obj is not None]
    for obj in target.objects:
        if obj is not None:
            ctx.scene.collection.objects.link(obj)
    entry["landed"] = True
    return Result(True, f"已落地 {len(landed)} 个物体", {"objects": landed})


REGISTRY.add(
    Operation(
        id="background.start",
        label="后台建造",
        description="在后台 Blender 进程中按已校验的规格建造，结果存入项目；不改动当前场景",
        params=(Param("spec", "str", 'JSON：{"items": [...]}，与 build.apply 相同', required=True),),
        run=_start_op,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="background.status",
        label="后台任务状态",
        description="查看后台建造是否运行中、完成或失败",
        params=(_JOB,),
        run=_status_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="background.stop",
        label="停止后台任务",
        description="停止仍在运行的后台建造进程（整棵进程树）",
        params=(_JOB,),
        run=_stop_op,
        undo=False,
        effect="destructive",
    )
)
REGISTRY.add(
    Operation(
        id="background.land",
        label="落地后台结果",
        description="把已完成的后台建造物体追加到当前场景（同名拒绝），整批一次可撤销",
        params=(_JOB,),
        run=_land_op,
        effect="undoable",
    )
)
