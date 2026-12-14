# SPDX-License-Identifier: GPL-3.0-only
# Behaviour (stdio JSON-RPC, protocol 2025-06-18, tools only) follows MRelay/mcp/client.py; code is new.
"""MCP stdio client. Servers start only through core.procenv, with an allowlisted environment and no shell."""

from __future__ import annotations

import contextlib
import itertools
import json
import queue
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import procenv

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "MRelay", "version": "0.2.0"}
MAX_MESSAGE = 8 * 1024 * 1024
MAX_TEXT = 8000


class MCPError(RuntimeError):
    pass


class MCPTimeout(MCPError):
    pass


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str
    args: tuple[str, ...] = ()


@dataclass
class ToolResult:
    text: str
    is_error: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def parse_servers(data: Mapping[str, Any]) -> dict[str, ServerSpec]:
    """Read the `mcpServers` table of an agent config; disabled or incomplete entries are skipped."""
    raw = data.get("mcpServers", {})
    if not isinstance(raw, Mapping):
        raise ValueError("mcpServers must be an object")
    servers: dict[str, ServerSpec] = {}
    for name, entry in raw.items():
        if not isinstance(entry, Mapping) or entry.get("disabled") or not entry.get("command"):
            continue
        command, args = entry["command"], entry.get("args", [])
        if (
            not isinstance(command, str)
            or not isinstance(args, list)
            or not all(isinstance(a, str) for a in args)
        ):
            raise ValueError(f"check MCP arguments for {name}")
        servers[str(name)] = ServerSpec(str(name), command, tuple(args))
    return servers


class StdioClient:
    def __init__(
        self,
        policy: procenv.Policy,
        spec: ServerSpec,
        *,
        feature: str = "mcp",
        cwd: Path | None = None,
        env_extra: Mapping[str, str] | None = None,
        env_allow: frozenset[str] = frozenset(),
    ) -> None:
        self.name = spec.name
        self._spawn_args = (policy, [spec.command, *spec.args])
        self._spawn_kwargs = {"feature": feature, "cwd": cwd, "env_extra": env_extra, "env_allow": env_allow}
        self._proc = None
        self._ids = itertools.count(1)
        self._pending: dict[int, queue.Queue] = {}
        self._pending_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self.capabilities: dict[str, Any] = {}
        self.tools: list[dict[str, Any]] = []

    def start(self, timeout: float = 60.0) -> None:
        policy, argv = self._spawn_args
        self._proc = procenv.spawn(policy, argv, **self._spawn_kwargs)
        threading.Thread(target=self._read, name=f"mcp-{self.name}", daemon=True).start()
        info = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
            timeout=timeout,
        )
        if info.get("protocolVersion") != PROTOCOL_VERSION:
            self.stop()
            raise MCPError(f"{self.name}: unsupported protocol {info.get('protocolVersion')!r}")
        self.capabilities = dict(info.get("capabilities") or {})
        self.notify("notifications/initialized")
        self.refresh_tools(timeout)

    def refresh_tools(self, timeout: float = 30.0) -> None:
        self.tools = list(self.request("tools/list", {}, timeout=timeout).get("tools", []))

    def call_tool(self, tool: str, arguments: Mapping[str, Any], timeout: float = 120.0) -> ToolResult:
        if tool not in {t.get("name") for t in self.tools}:
            raise MCPError(f"{self.name}: unknown tool {tool!r}")
        result = self.request("tools/call", {"name": tool, "arguments": dict(arguments)}, timeout=timeout)
        text = "\n".join(
            str(part.get("text", "")) for part in result.get("content", []) if part.get("type") == "text"
        )
        return ToolResult(text[:MAX_TEXT], bool(result.get("isError")), result)

    def request(self, method: str, params: Mapping[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        identifier = next(self._ids)
        box: queue.Queue = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending[identifier] = box
        try:
            self._write({"jsonrpc": "2.0", "id": identifier, "method": method, "params": dict(params)})
            try:
                message = box.get(timeout=timeout)
            except queue.Empty:
                raise MCPTimeout(f"{self.name}: {method} timed out after {timeout:.0f}s") from None
        finally:
            with self._pending_lock:
                self._pending.pop(identifier, None)
        if isinstance(message, Exception):
            raise message
        if "error" in message:
            error = message["error"] if isinstance(message["error"], dict) else {}
            raise MCPError(f"{self.name}: {error.get('message', method)}")
        return message.get("result") or {}

    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": dict(params or {})})

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            procenv.stop(proc)

    def _write(self, message: Mapping[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError(f"{self.name}: server is not running")
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        if len(data) > MAX_MESSAGE:
            raise MCPError(f"{self.name}: outgoing message exceeds {MAX_MESSAGE} bytes")
        with self._write_lock:
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
            except (OSError, ValueError) as error:
                raise MCPError(f"{self.name}: server stopped while sending") from error

    def _read(self) -> None:
        error: Exception = MCPError(f"{self.name}: server stopped")
        stream = self._proc.stdout if self._proc else None
        try:
            while stream is not None and (raw := stream.readline(MAX_MESSAGE + 1)):
                if len(raw) > MAX_MESSAGE:
                    raise MCPError(f"{self.name}: incoming message exceeds {MAX_MESSAGE} bytes")
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                if "id" in message and ("result" in message or "error" in message):
                    self._deliver(message["id"], message)
                elif "id" in message and "method" in message:
                    self._write(
                        {
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {"code": -32601, "message": "unsupported"},
                        }
                    )
        except (OSError, ValueError, MCPError) as exc:
            error = exc if isinstance(exc, MCPError) else MCPError(f"{self.name}: {exc}")
        finally:
            with self._pending_lock:
                boxes = list(self._pending.values())
            for box in boxes:
                with contextlib.suppress(queue.Full):
                    box.put_nowait(error)

    def _deliver(self, identifier: Any, message: dict) -> None:
        with self._pending_lock:
            box = self._pending.get(identifier)
        if box is not None:
            with contextlib.suppress(queue.Full):
                box.put_nowait(message)

    def __enter__(self) -> StdioClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
