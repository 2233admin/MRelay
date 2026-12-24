# SPDX-License-Identifier: GPL-3.0-only
# ACP v1 over stdio (Tripo InfHeartOS agent/acp/client.py); bridge and local agent folded in. Code is new.
"""ACP v1 client. External agents start through core.procenv; the built-in local agent runs in-process and
reaches its model only through core.egress on a registered loopback port."""

from __future__ import annotations

import itertools
import json
import queue
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..core import egress, procenv
from ..generation import llm

PROTOCOL_VERSION = 1
MAX_FRAME = 32 * 1024 * 1024
CLIENT_INFO = {"name": "mrelay", "title": "MRelay", "version": "0.2.0"}

Handler = Callable[[str, dict], Any]


class ACPError(RuntimeError):
    def __init__(self, message: str, code: int = 0) -> None:
        super().__init__(message)
        self.code = code


class _StdioTransport:
    def __init__(
        self, policy: procenv.Policy, argv: Sequence[str], *, cwd: Path | None, env_extra, env_allow
    ):
        self._proc = procenv.spawn(
            policy, argv, feature="acp", cwd=cwd, env_extra=env_extra, env_allow=env_allow
        )
        self._frames: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, name="acp-reader", daemon=True).start()

    def _read(self) -> None:
        error: str = "ACP agent disconnected"
        try:
            while raw := self._proc.stdout.readline(MAX_FRAME + 1):
                if len(raw) > MAX_FRAME:
                    raise ValueError("ACP message exceeds the supported size")
                message = json.loads(raw)
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    raise ValueError("invalid ACP JSON-RPC message")
                self._frames.put(message)
        except (OSError, ValueError) as exc:
            error = str(exc)
        self._frames.put(error)

    def send(self, message: dict) -> None:
        try:
            self._proc.stdin.write(
                (json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False) + "\n").encode()
            )
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise ACPError("ACP agent disconnected while sending") from exc

    def recv(self, timeout: float) -> dict | str | None:
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        procenv.stop(self._proc)


class _LocalTransport:
    def __init__(self, agent: LocalModelAgent) -> None:
        self._agent = agent
        self._frames: queue.Queue = queue.Queue()

    def send(self, message: dict) -> None:
        for reply in self._agent.handle(message):
            self._frames.put(reply)

    def recv(self, timeout: float) -> dict | str | None:
        try:
            return self._frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._agent.close()


class ACPConnection:
    """One caller at a time; requests are serialized and notifications are passed to the handler."""

    def __init__(self, transport) -> None:
        self._transport = transport
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    @classmethod
    def spawn(
        cls,
        policy: procenv.Policy,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        env_extra: Mapping[str, str] | None = None,
        env_allow: frozenset[str] = frozenset(),
    ) -> ACPConnection:
        return cls(_StdioTransport(policy, argv, cwd=cwd, env_extra=env_extra, env_allow=env_allow))

    @classmethod
    def local(cls, agent: LocalModelAgent) -> ACPConnection:
        return cls(_LocalTransport(agent))

    def request(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        handle: Handler | None = None,
        cancel: threading.Event | None = None,
        timeout: float = 60.0,
    ) -> dict:
        with self._lock:
            return self._request(method, dict(params), handle, cancel, timeout)

    def _request(self, method, params, handle, cancel, timeout) -> dict:
        if cancel is not None and cancel.is_set():
            raise ACPError("Cancelled")
        identifier = next(self._ids)
        self._transport.send({"id": identifier, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        cancelling = False
        while True:
            if cancel is not None and cancel.is_set() and not cancelling:
                if method != "session/prompt":
                    raise ACPError("Cancelled")
                self._transport.send(
                    {"method": "session/cancel", "params": {"sessionId": params.get("sessionId")}}
                )
                cancelling = True
                deadline = min(deadline, time.monotonic() + 3.0)
            if time.monotonic() > deadline:
                raise ACPError("Cancelled" if cancelling else f"ACP timed out during {method}")
            frame = self._transport.recv(0.1)
            if frame is None:
                continue
            if isinstance(frame, str):
                raise ACPError(frame)
            if "method" in frame:
                self._incoming(frame, handle)
            elif frame.get("id") == identifier:
                if "error" in frame:
                    error = frame["error"] if isinstance(frame["error"], dict) else {}
                    raise ACPError(str(error.get("message") or method), int(error.get("code", 0)))
                result = frame.get("result")
                return result if isinstance(result, dict) else {}

    def _incoming(self, frame: dict, handle: Handler | None) -> None:
        arguments = frame.get("params") or {}
        answer = handle(frame["method"], arguments) if handle is not None else None
        if "id" not in frame:
            return
        if answer is None:
            self._transport.send({"id": frame["id"], "error": {"code": -32601, "message": "unsupported"}})
        else:
            self._transport.send({"id": frame["id"], "result": answer})

    def initialize(self, *, handle: Handler | None = None, timeout: float = 60.0) -> dict:
        info = self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": {}, "clientInfo": CLIENT_INFO},
            handle=handle,
            timeout=timeout,
        )
        if info.get("protocolVersion") != PROTOCOL_VERSION:
            raise ACPError(f"Unsupported ACP protocol version: {info.get('protocolVersion')}")
        return info

    def close(self, session_id: str = "") -> None:
        if session_id:
            try:
                with self._lock:
                    self._request("session/close", {"sessionId": session_id}, None, None, 3.0)
            except ACPError:
                pass
        self._transport.close()


class LocalModelAgent:
    """Single-session ACP agent on the local model service (generation.llm, registered loopback port)."""

    SYSTEM = (
        "你是 Blender 5.3 制作助手，简洁回答。依据实际提供的上下文回答问题。"
        "无法直接操作场景，不声称完成了操作。"
    )

    def __init__(self, policy: egress.Policy, port: int, *, model: str = "", max_tokens: int = 680):
        self._policy = policy
        self._port = port
        self._model = model
        self._max_tokens = max_tokens
        self._session = uuid.uuid4().hex
        self._history: list[dict[str, str]] = []

    def close(self) -> None:
        self._history.clear()

    def handle(self, message: dict) -> list[dict]:
        method = message.get("method")
        identifier = message.get("id")
        if identifier is None:
            return []
        try:
            if method == "initialize":
                result: dict = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "agentInfo": {"name": "MRelay", "version": "0.2.0"},
                    "agentCapabilities": {},
                    "authMethods": [],
                }
            elif method == "session/new":
                self._history.clear()
                self._session = uuid.uuid4().hex
                result = {"sessionId": self._session}
            elif method == "session/close":
                return [{"jsonrpc": "2.0", "id": identifier, "result": {}}]
            elif method == "session/prompt" and message["params"].get("sessionId") == self._session:
                return self._prompt(identifier, message["params"])
            else:
                return [
                    {
                        "jsonrpc": "2.0",
                        "id": identifier,
                        "error": {"code": -32601, "message": "Unknown method"},
                    }
                ]
            return [{"jsonrpc": "2.0", "id": identifier, "result": result}]
        except (egress.EgressDenied, llm.ServiceError, OSError, ValueError, KeyError) as error:
            return [
                {"jsonrpc": "2.0", "id": identifier, "error": {"code": -32603, "message": str(error)[:300]}}
            ]

    def _prompt(self, identifier, params: dict) -> list[dict]:
        prompt = "".join(
            block.get("text", "") for block in params.get("prompt", []) if block.get("type") == "text"
        )
        model = self._model or llm.models(self._policy, self._port)[0]
        transcript = "\n".join(
            ("用户：" if turn["role"] == "user" else "助手：") + turn["content"] for turn in self._history
        )
        user = (f"以下是历史对话：\n{transcript}\n\n" if transcript else "") + "当前问题：" + prompt
        text = llm.chat(
            self._policy,
            self._port,
            model=model,
            system=self.SYSTEM,
            user=user,
            name="reply",
            temperature=0.2,
            max_tokens=self._max_tokens,
        )
        self._history.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": text}])
        while len(self._history) > 2 and sum(len(t["content"]) for t in self._history) > 6000:
            del self._history[:2]
        update = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": self._session,
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}},
            },
        }
        return [update, {"jsonrpc": "2.0", "id": identifier, "result": {"stopReason": "end_turn"}}]
