# SPDX-License-Identifier: GPL-3.0-only
"""Notification operations. The local log comes first; a webhook needs a human-set standing permission."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlsplit

from ..core import egress
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

FEATURE = "notify.webhook"
WEBHOOK_TIMEOUT = 10.0
MAX_WEBHOOK_BYTES = 64 * 1024


def _host(context: Any) -> Any:
    if hasattr(context, "egress_policy"):
        return context
    from ..blender import prefs

    return prefs


def _forward(host: Any, entry: dict[str, Any]) -> str:
    url = host.webhook_url()
    if not url:
        return "未配置 Webhook"
    policy = host.egress_policy()
    hostname = (urlsplit(url).hostname or "").lower()
    if (hostname, FEATURE) not in policy.standing:
        return "未送达：需在偏好设置中加入外网白名单并开启 Webhook 长期许可"
    try:
        answer = egress.request(
            policy,
            "POST",
            url,
            feature=FEATURE,
            body=logic.webhook_body(entry),
            headers={"Content-Type": "application/json"},
            timeout=WEBHOOK_TIMEOUT,
            max_bytes=MAX_WEBHOOK_BYTES,
        )
    except Exception as error:
        return f"未送达：{type(error).__name__}"
    return "已发送" if 200 <= answer.status < 300 else f"未送达：HTTP {answer.status}"


def _send(context: Any, v: dict) -> Result:
    host = _host(context)
    fields = logic.validate(v["title"], v["body"], v["severity"], v["source"], v["key"])
    entry = logic.append(logic.log_path(host.project_root()), fields, time.time())
    outputs: dict[str, Any] = {"id": entry["id"]}
    if v["forward"]:
        outputs["webhook"] = _forward(host, entry)
    return Result(True, f"已记录通知：{entry['title']}", outputs)


def _clear(context: Any, v: dict) -> Result:
    host = _host(context)
    count = logic.clear(logic.log_path(host.project_root()))
    return Result(True, f"已清空 {count} 条通知", {"cleared": count})


REGISTRY.add(
    Operation(
        id="notify.send",
        label="发送通知",
        description="记录一条重要结果、警告或错误，显示在 Agent 面板；可选转发到已配置的 Webhook",
        params=(
            Param("title", "str", "标题", required=True),
            Param("body", "str", "正文（勿包含密钥或用户未要求发送的私人数据）", default=""),
            Param("severity", "enum", "严重程度", default="info", choices=logic.SEVERITIES),
            Param("source", "str", "来源（如定时规划或操作名）", default=""),
            Param("key", "str", "同 key 的通知在列表中取代旧条目", default=""),
            Param("forward", "bool", "是否转发到 Webhook（需已配置并开启长期许可）", default=False),
        ),
        run=_send,
        undo=False,
        agent=True,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="notify.clear",
        label="清空通知",
        description="删除本机通知记录",
        params=(),
        run=_clear,
        undo=False,
        agent=False,
        effect="destructive",
    )
)
