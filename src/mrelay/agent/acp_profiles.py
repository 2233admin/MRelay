# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/acp/profiles.py and agent_config.json acp_agents (lines 3-10).
# Pure: finding a program is a PATH lookup only; nothing here starts a process.
"""External ACP agent presets. A program runs only when its absolute path is registered in core.procenv."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    command: str
    args: tuple[str, ...]


PRESETS: tuple[Preset, ...] = (
    Preset("codex", "Codex", "npx", ("--yes", "@agentclientprotocol/codex-acp@2.13.0")),
    Preset("claude", "Claude Agent", "npx", ("--yes", "@agentclientprotocol/claude-agent-acp@0.115.1")),
    Preset("opencode", "OpenCode", "opencode", ("acp",)),
    Preset("antigravity", "Antigravity", "agy", ("acp",)),
    Preset("dsh", "DeepSeek Harness", "dsh", ("--profile", "acp")),
    Preset("workbuddy", "WorkBuddy", "npx", ("--yes", "@tencent-ai/codebuddy-code@2.191.0", "--acp")),
)


def by_key(key: str) -> Preset:
    for preset in PRESETS:
        if preset.key == key:
            return preset
    raise ValueError(f"未知的外部代理预设：{key}")


def from_config(entries: Mapping) -> tuple[Preset, ...]:
    """User entries that replace or add presets. Malformed entries are skipped, as the original does."""
    found: dict[str, Preset] = {p.key: p for p in PRESETS}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key or not isinstance(entry, Mapping):
            continue
        command, args = entry.get("command"), entry.get("args", [])
        if not isinstance(command, str) or not command.strip() or not isinstance(args, list):
            continue
        if not all(isinstance(arg, str) for arg in args):
            continue
        found[key] = Preset(key, str(entry.get("name") or key), command, tuple(args))
    return tuple(found.values())


def locate(preset: Preset, search_path: str | None = None) -> str:
    """Absolute path of the preset's command on PATH, or '' when it is not installed here."""
    path = os.environ.get("PATH", "") if search_path is None else search_path
    return shutil.which(preset.command, path=path) or ""


def status(preset: Preset, registered: frozenset[Path], search_path: str | None = None) -> dict[str, object]:
    """Install and registration state, without logging in or starting the agent."""
    found = locate(preset, search_path)
    resolved = Path(found).resolve() if found else None
    is_registered = resolved is not None and resolved in {p.resolve() for p in registered}
    if not found:
        reason = "本机未找到该程序"
    elif not is_registered:
        reason = "程序存在但未在偏好设置的可启动程序中登记"
    else:
        reason = "已登记，可由人工连接；登录状态未检查"
    return {
        "key": preset.key,
        "name": preset.name,
        "installed": bool(found),
        "registered": is_registered,
        "reason": reason,
    }
