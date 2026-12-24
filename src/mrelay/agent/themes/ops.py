# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/theme_collections/service.py (collection store, project scoped)
"""theme.* operations: theme collections are plans saved in the project's .mrelay/themes folder."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ...blender import prefs
from ...core.ops import REGISTRY, Operation, Param, Result, inside
from . import logic

_FOLDER = "themes"


def _root() -> Path:
    return prefs.project_root()


def _path(collection: str) -> Path:
    name = logic.identifier(collection)
    folder = inside(_root() / ".mrelay" / _FOLDER, _root())
    return folder / f"{name}.json"


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_op(ctx, v):
    plan = logic.ThemePlan.parse(json.loads(v["plan_json"]))
    path = _path(v["collection"])
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "collection": v["collection"],
        "digest": plan.digest,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "plan": plan.to_dict(),
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return Result(
        True,
        f"主题集合 {v['collection']} 已保存：{len(plan.slots)} 个资产，{len(plan.scenes)} 个场景",
        {"collection": v["collection"], "digest": plan.digest},
    )


def _load_op(ctx, v):
    path = _path(v["collection"])
    if not path.is_file():
        raise ValueError(f"没有主题集合：{v['collection']}")
    record = _read(path)
    return Result(True, f"主题集合 {v['collection']}", record)


def _list_op(ctx, v):
    folder = _root() / ".mrelay" / _FOLDER
    rows = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            record = _read(path)
            rows.append(
                {
                    "collection": record["collection"],
                    "digest": record["digest"],
                    "saved_at": record["saved_at"],
                }
            )
    return Result(True, f"{len(rows)} 个主题集合", {"collections": rows})


def _remove_op(ctx, v):
    path = _path(v["collection"])
    if not path.is_file():
        raise ValueError(f"没有主题集合：{v['collection']}")
    path.unlink()
    return Result(True, f"已删除主题集合 {v['collection']}", {"collection": v["collection"]})


_COLLECTION = Param(
    "collection", "str", "主题集合编号（1 到 64 字，字母、数字、下划线或连字符）", required=True
)

REGISTRY.add(
    Operation(
        id="theme.save",
        label="保存主题集合",
        description="校验并保存主题集合方案（资产槽位与场景实例）到项目目录；不调用生成服务",
        params=(
            _COLLECTION,
            Param("plan_json", "str", "方案（JSON，含 style、assumptions、slots、scenes）", required=True),
        ),
        run=_save_op,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="theme.load",
        label="读取主题集合",
        description="读取项目中保存的主题集合方案与摘要",
        params=(_COLLECTION,),
        run=_load_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="theme.list",
        label="列出主题集合",
        description="列出项目中保存的主题集合编号、摘要与保存时间",
        params=(),
        run=_list_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="theme.remove",
        label="删除主题集合",
        description="删除项目中保存的主题集合方案",
        params=(_COLLECTION,),
        run=_remove_op,
        undo=False,
        effect="destructive",
    )
)
