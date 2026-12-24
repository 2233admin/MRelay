# SPDX-License-Identifier: GPL-3.0-only
# Automatic actions on project open. Ported in intent from InfHeartOS scheduled/service.py (missed
# occurrences) and acp/detect.py (install check). Each action has an on/off switch in preferences.
"""Pure: callers pass the switch states and the facts; this returns the local notices to record."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Action:
    key: str
    label: str
    default: bool
    note: str


ACTIONS: tuple[Action, ...] = (
    Action(
        "auto_notify_missed",
        "打开项目时记录错过的定时规划",
        True,
        "只写本机通知，不起草计划，不联网；默认开启",
    ),
    Action(
        "auto_acp_check",
        "打开项目时检查外部代理是否安装",
        False,
        "只查找 PATH 与登记状态，不启动代理，不检查登录；默认关闭",
    ),
)


def notices_on_open(
    enabled: Mapping[str, bool],
    missed: Sequence[Mapping[str, Any]],
    acp_rows: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, str]]:
    """Notification fields for the switches that are on. A switch that is off returns nothing."""
    notices: list[dict[str, str]] = []
    if enabled.get("auto_notify_missed"):
        for row in missed:
            notices.append(
                {
                    "title": f"错过定时规划：{row['brief']}",
                    "body": f"打开项目前有 {row['count']} 次未执行，已跳过，未起草计划",
                    "severity": "warning",
                    "source": "scheduling",
                    "key": f"missed:{row['id']}",
                }
            )
    if enabled.get("auto_acp_check") and acp_rows is not None:
        installed = [str(r["name"]) for r in acp_rows if r.get("installed")]
        notices.append(
            {
                "title": "外部代理安装检查",
                "body": "本机已安装：" + ("、".join(installed) if installed else "无"),
                "severity": "info",
                "source": "acp",
                "key": "acp-check",
            }
        )
    return notices
