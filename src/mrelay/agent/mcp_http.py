# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/mcp/client.py (Streamable HTTP client, 1119).
# Loopback only: remote servers need a reviewed consent path in core.egress, not added here.
"""MCP Streamable HTTP client for loopback servers. Requests go through core.egress on a registered port."""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping
from typing import Any

from ..core import egress
from .mcp_client import CLIENT_INFO, MAX_MESSAGE, PROTOCOL_VERSION, MCPError, ProtocolMethods

FEATURE = "mcp.http"


class HttpClient(ProtocolMethods):
    def __init__(
        self,
        policy: egress.Policy,
        url: str,
        *,
        name: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if not egress.parse(url).loopback:
            raise MCPError(f"{name}: only loopback MCP servers are supported over HTTP")
        self.name = name
        self._policy = policy
        self._url = url
        self._headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self._session = ""
        self._ids = itertools.count(1)
        self.capabilities: dict[str, Any] = {}
        self.tools: list[dict[str, Any]] = []

    def start(self, timeout: float = 60.0) -> None:
        info = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
            timeout=timeout,
        )
        if info.get("protocolVersion") != PROTOCOL_VERSION:
            raise MCPError(f"{self.name}: unsupported protocol {info.get('protocolVersion')!r}")
        self.capabilities = dict(info.get("capabilities") or {})
        self.notify("notifications/initialized")
        self.refresh_tools(timeout)

    def request(self, method: str, params: Mapping[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        identifier = next(self._ids)
        message = {"jsonrpc": "2.0", "id": identifier, "method": method, "params": dict(params)}
        response = self._post(message, timeout)
        reply = _pick(response.body, response.headers.get("content-type", ""), identifier)
        if reply is None:
            raise MCPError(f"{self.name}: {method} got no reply")
        if "error" in reply:
            error = reply["error"] if isinstance(reply["error"], dict) else {}
            raise MCPError(f"{self.name}: {error.get('message', method)}")
        return reply.get("result") or {}

    def notify(self, method: str, params: Mapping[str, Any] | None = None, timeout: float = 30.0) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": dict(params or {})}, timeout)

    def stop(self) -> None:
        self._session = ""

    def _post(self, message: Mapping[str, Any], timeout: float) -> egress.Response:
        data = json.dumps(message, ensure_ascii=False).encode("utf-8")
        if len(data) > MAX_MESSAGE:
            raise MCPError(f"{self.name}: outgoing message exceeds {MAX_MESSAGE} bytes")
        headers = {
            **self._headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self._session:
            headers["Mcp-Session-Id"] = self._session
        response = egress.request(
            self._policy,
            "POST",
            self._url,
            feature=FEATURE,
            body=data,
            headers=headers,
            timeout=timeout,
            max_bytes=MAX_MESSAGE,
        )
        session = response.headers.get("mcp-session-id", "")
        if session:
            self._session = session
        if response.status not in (200, 202):
            raise MCPError(f"{self.name}: HTTP {response.status}")
        return response


def _pick(body: bytes, content_type: str, identifier: int) -> dict | None:
    """The reply with this request id, from a JSON body or from an event stream."""
    if not body:
        return None
    if "text/event-stream" in content_type:
        frames = [
            line[5:].strip()
            for line in body.decode("utf-8", "replace").splitlines()
            if line.startswith("data:")
        ]
    else:
        frames = [body.decode("utf-8", "replace")]
    for frame in frames:
        try:
            value = json.loads(frame)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("id") == identifier:
            return value
    return None
