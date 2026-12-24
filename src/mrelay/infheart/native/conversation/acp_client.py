# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/agent/acp/client.py. MRelay 2026-12-14: client identity, supported capabilities.
"""ACP v1 over stdio. One caller owns a connection and its ordered event stream."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence

MAX_FRAME = 32 * 1024 * 1024
MAX_STARTUP_OUTPUT = 256 * 1024


class PendingResponse:
    """A client form completed by the UI while protocol updates keep flowing."""

    def __init__(self, poll: Callable[[bool, bool], dict | None]) -> None:
        self.poll = poll


EventHandler = Callable[[str, dict], dict | PendingResponse | None]


class ACPError(RuntimeError):
    def __init__(self, message: str, code: int = 0) -> None:
        super().__init__(message)
        self.code = code


class ACPConnection:
    def __init__(self, command: Sequence[str], cwd: Path, env: Mapping[str, str], *,
                 skip_startup_output: bool = False) -> None:
        self._proc = subprocess.Popen(
            list(command), cwd=cwd, env=dict(env), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=os.name == "posix",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self._frames: queue.Queue[dict | str] = queue.Queue()
        self._ids = itertools.count(1)
        self._close_lock = threading.Lock()
        self._requests = threading.Lock()
        self.closed = threading.Event()
        threading.Thread(target=self._read, args=(skip_startup_output,), name="acp-reader", daemon=True).start()

    def _read(self, skip_startup_output: bool) -> None:
        stream = self._proc.stdout
        assert stream is not None
        error = "ACP agent disconnected"
        startup_bytes = 0
        try:
            while raw := stream.readline(MAX_FRAME + 1):
                if len(raw) > MAX_FRAME:
                    raise ValueError("ACP message exceeds the supported size")
                try:
                    message = json.loads(raw)
                except ValueError:
                    if not skip_startup_output:
                        raise
                    message = None
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    if not skip_startup_output:
                        raise ValueError("Invalid ACP JSON-RPC message")
                    # WorkBuddy's startup banner can include its local gateway password.
                    startup_bytes += len(raw)
                    if startup_bytes > MAX_STARTUP_OUTPUT:
                        raise ValueError("ACP agent emitted too much startup output")
                    continue
                skip_startup_output = False
                self._frames.put(message)
        except (OSError, ValueError) as exc:
            error = str(exc)
        finally:
            self.closed.set()
            self._frames.put(error)

    def _write(self, data: dict) -> None:
        stream = self._proc.stdin
        assert stream is not None
        try:
            stream.write((json.dumps({"jsonrpc": "2.0", **data}, ensure_ascii=False) + "\n").encode())
            stream.flush()
        except (OSError, ValueError) as exc:
            raise ACPError("ACP agent disconnected while sending") from exc

    def request(self, method: str, params: dict, handle: EventHandler,
                cancel: threading.Event, *, timeout: float = 60.0, permitted: Callable[[], bool] | None = None) -> dict:
        """Dispatch reverse requests and notifications while the request is outstanding."""
        with self._requests:
            return self._request(method, params, handle, cancel, timeout, permitted)

    def _request(self, method: str, params: dict, handle: EventHandler,
                 cancel: threading.Event, timeout: float, permitted: Callable[[], bool] | None = None) -> dict:
        if cancel.is_set():
            raise ACPError("Cancelled")
        identifier = next(self._ids)
        self._write({"id": identifier, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        cancelling = False
        forms: dict[str | int, PendingResponse] = {}
        completed: dict | None = None
        try:
            while True:
                if permitted is not None and not permitted():
                    cancel.set()
                if cancel.is_set() and not cancelling:
                    if method != "session/prompt":
                        raise ACPError("Cancelled")
                    self._write({"method": "session/cancel", "params": {"sessionId": params["sessionId"]}})
                    cancelling = True
                    deadline = min(deadline, time.monotonic() + 3.0)
                if time.monotonic() > deadline:
                    raise ACPError("Cancelled" if cancelling else f"ACP timed out during {method}")
                for reply_id, form in tuple(forms.items()):
                    result = form.poll(completed is not None, cancelling)
                    if result is not None:
                        self._write({"id": reply_id, "result": result})
                        del forms[reply_id]
                if completed is not None and not forms:
                    return completed
                try:
                    message = self._frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(message, str):
                    code = self._proc.poll()
                    raise ACPError(f"{message} (exit {code}). Check the configured ACP executable." if code else message)
                incoming = message.get("method")
                if incoming is not None:
                    arguments = message.get("params") or {}
                    if incoming in ("$/cancel_request", "$/cancelRequest", "notifications/cancelled"):
                        reply_id = arguments.get("requestId", arguments.get("id"))
                        form = forms.pop(reply_id, None)
                        if form:
                            form.poll(False, True)
                            self._write({"id": reply_id, "error": {"code": -32800, "message": "Request cancelled"}})
                        continue
                    answer = handle(incoming, arguments)
                    if isinstance(answer, PendingResponse) and "id" in message:
                        forms[message["id"]] = answer
                        continue
                    if "id" in message:
                        response = ({"result": answer} if answer is not None else
                                    {"error": {"code": -32601, "message": "Unsupported ACP client method"}})
                        self._write({"id": message["id"], **response})
                elif message.get("id") == identifier:
                    if "error" in message:
                        error = message["error"]
                        code = int(error.get("code", 0))
                        data = error.get("data")
                        details = data.get("details") if isinstance(data, dict) else None
                        reason = details.strip() if code == -32603 and isinstance(details, str) else ""
                        raise ACPError(reason or str(error.get("message") or method), code)
                    result = message.get("result")
                    completed = result if isinstance(result, dict) else {}
        finally:
            for form in forms.values():
                form.poll(False, True)

    def close(self, session_id: str = "") -> None:
        with self._close_lock:
            if session_id and not self.closed.is_set() and self._requests.acquire(blocking=False):
                try:
                    self._request("session/close", {"sessionId": session_id}, lambda method, params: None,
                                  threading.Event(), 3.0)
                except ACPError:
                    pass
                finally:
                    self._requests.release()
            if self._proc.stdin and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(self._proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    self._proc.kill()
                self._proc.wait()
            self.closed.set()
            for stream in (self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    stream.close()


def initialize(connection: ACPConnection, handle: EventHandler, cancel: threading.Event, *,
               timeout: float = 60.0, permitted: Callable[[], bool] | None = None) -> dict:
    info = connection.request("initialize", {
        "protocolVersion": 1, "clientCapabilities": {},
        "clientInfo": {"name": "mrelay", "title": "MRelay", "version": "0.1"},
    }, handle, cancel, timeout=timeout, permitted=permitted)
    if info.get("protocolVersion") != 1:
        raise ACPError(f"Unsupported ACP protocol version: {info.get('protocolVersion')}")
    return info
