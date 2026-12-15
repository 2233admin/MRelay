"""Launch profiles are user configuration; saved conversations hold only the stable key."""
from __future__ import annotations

from dataclasses import dataclass


ANTIGRAVITY_KEY = "antigravity"
DSH_KEY = "dsh"
WORKBUDDY_KEY = "workbuddy"
WORKBUDDY_PACKAGE = "@tencent-ai/codebuddy-code@2.191.0"
CLAUDE_ACP_PACKAGE = "@agentclientprotocol/claude-agent-acp"
CLAUDE_ACP_VERSION = "0.115.1"


@dataclass(frozen=True)
class AgentProfile:
    key: str
    name: str
    command: str
    args: tuple[str, ...]
    env: dict[str, str]

    @property
    def uses_codex_npx(self) -> bool:
        return self.key == "codex" and self.command == "npx"

    @property
    def uses_claude_npx(self) -> bool:
        return (self.key == "claude" and self.command == "npx"
                and self.args == ("--yes", f"{CLAUDE_ACP_PACKAGE}@{CLAUDE_ACP_VERSION}"))

    @property
    def uses_workbuddy_npx(self) -> bool:
        return (self.key == WORKBUDDY_KEY and self.command == "npx"
                and self.args == ("--yes", WORKBUDDY_PACKAGE, "--acp"))

    @property
    def npm_adapter_package(self) -> str:
        if self.uses_claude_npx or self.uses_workbuddy_npx:
            return self.args[1]
        if (self.uses_codex_npx and len(self.args) == 2 and self.args[0] == "--yes"
                and self.args[1].startswith("@agentclientprotocol/codex-acp@")):
            return self.args[1]
        return ""

    @property
    def is_antigravity(self) -> bool:
        return self.key == ANTIGRAVITY_KEY


def profiles(entries: dict) -> dict[str, AgentProfile]:
    result: dict[str, AgentProfile] = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key or key == "genesis" or not isinstance(entry, dict):
            continue
        command, args, env = entry.get("command"), entry.get("args", []), entry.get("env", {})
        if not isinstance(command, str) or not command.strip() or not isinstance(args, list):
            continue
        if not all(isinstance(arg, str) for arg in args) or not isinstance(env, dict):
            continue
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            continue
        result[key] = AgentProfile(key, str(entry.get("name") or key), command, tuple(args), dict(env))
    return result
