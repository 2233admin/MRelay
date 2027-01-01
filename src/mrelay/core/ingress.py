"""The only module allowed to listen on a socket. MCP over Streamable HTTP, loopback only, stateless JSON.

It never makes outbound connections. Bodies run through an injected executor so that bpy calls
stay on the main thread; the gateway itself is pure and tested without a socket."""

from __future__ import annotations

import base64
import contextlib
import hmac
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import audit
from .ops import Registry, Result, inside

PROTOCOL_VERSION = "2025-06-18"
ACCEPTED_VERSIONS = (PROTOCOL_VERSION, "2026-07-28")
SERVER_VERSION = "0.2.0"
ENDPOINT = "/mcp"
MAX_BODY = 1 << 20
DRAIN_SECONDS = 1.0
MAX_RESOURCE = 256 * 1024
DESCRIPTOR = Path(".mrelay") / "mcp.json"
LOG = Path(".mrelay") / "ingress.jsonl"
NOTES = {
    "readonly": "只读",
    "undoable": "可撤销",
    "writes_files": "写文件",
    "merges": "合并工作场景",
    "destructive": "删除或覆盖数据",
}
IMAGE_OUTPUTS = {"observe.render": "path", "character.compare": "path"}
PARSE_ERROR, INVALID_REQUEST = -32700, -32600
METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL = -32601, -32602, -32603


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Scope:
    """What a tool call runs against. `context` is whatever the executor needs (for Blender, a scene)."""

    context: Any
    tier: str
    sandboxed: bool


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = ()


def _json(payload: Any, status: int = 200) -> Reply:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return Reply(status, body, (("Content-Type", "application/json"),))


def _error(status: int, text: str, headers: tuple[tuple[str, str], ...] = ()) -> Reply:
    plain = ("Content-Type", "text/plain; charset=utf-8")
    return Reply(status, text.encode("utf-8"), (plain, *headers))


def _finder(name: str, description: str, properties: dict, required: str) -> dict:
    schema = {"type": "object", "properties": properties, "required": [required]}
    return {"name": name, "description": description, "inputSchema": schema}


FINDERS = (
    _finder(
        "tools.find",
        "Find more MRelay tools by keyword (scatter, sandbox, library, usd...) and get their parameters. "
        "Only common tools are listed up front; run the others through tools.call.",
        {"query": {"type": "string"}},
        "query",
    ),
    _finder(
        "tools.call",
        "Run any tool returned by tools.find. The same permissions apply.",
        {"name": {"type": "string"}, "arguments": {"type": "object"}},
        "name",
    ),
)


class Door:
    """Who may come in: Host, Origin, the one-session token and the size of the body. Socket-free."""

    def __init__(self, origins: frozenset[str] = frozenset()):
        self.origins = origins
        self.token = ""
        self.hosts: frozenset[str] = frozenset()

    def arm(self, token: str, port: int) -> None:
        self.token = token
        self.hosts = frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})

    def local(self, head: Mapping[str, str]) -> Reply | None:
        """The refusal of a request from another site, None if it may go on."""
        if head.get("host") not in self.hosts:
            return _error(403, "forbidden host")
        origin = head.get("origin")
        if origin is not None and origin not in self.origins:
            return _error(403, "forbidden origin")
        return None

    def known(self, head: Mapping[str, str]) -> Reply | None:
        """The refusal of a request without the token, None if it has it."""
        scheme, _, value = head.get("authorization", "").partition(" ")
        if (
            not self.token
            or scheme != "Bearer"
            or not hmac.compare_digest(value.encode("utf-8"), self.token.encode("utf-8"))
        ):
            return _error(401, "unauthorized", (("WWW-Authenticate", "Bearer"),))
        return None

    def body(self, head: Mapping[str, str], read_body: Callable[[int], bytes]) -> Reply | bytes:
        length = head.get("content-length")
        if length is None:
            return _error(411, "length required")
        if not length.isdigit():
            return _error(400, "bad content length")
        if int(length) > MAX_BODY:
            return _error(413, "body too large")
        body = read_body(int(length))
        return body if len(body) == int(length) else _error(400, "short body")


class Gateway(Door):
    """The door of the MCP service, and its JSON-RPC dispatch."""

    def __init__(
        self,
        *,
        registry: Registry,
        root: Path,
        scope: Callable[[], Scope],
        executor: Callable[[Callable[[], Any]], Any],
        skills_root: Path | None = None,
        origins: frozenset[str] = frozenset(),
        core: tuple[str, ...] | None = None,
        presenter: Callable[[dict, Callable[[str, dict], Result]], Result] | None = None,
    ):
        super().__init__(origins)
        self.registry = registry
        self.root = root
        self.scope = scope
        self.executor = executor
        self.skills_root = skills_root
        self.presenter = presenter  # plays builtin.run visibly, on this worker thread
        self.core = core  # None lists every tool up front

    @property
    def log_path(self) -> Path:
        return self.root / LOG

    @property
    def runs_path(self) -> Path:
        return self.root / ".mrelay" / "runs.jsonl"

    def handle(
        self, method: str, path: str, headers: Mapping[str, str], read_body: Callable[[int], bytes]
    ) -> Reply:
        started = time.perf_counter()
        head = {str(k).lower(): str(v) for k, v in headers.items()}
        name, tool, ok = "-", "", False
        try:
            reply = self._admit(method, path, head, read_body)
            if isinstance(reply, Reply):
                return reply
            message = reply
            name = message.get("method", "-") if isinstance(message, dict) else "-"
            params = message.get("params") if isinstance(message, dict) else None
            tool = params.get("name", "") if name == "tools/call" and isinstance(params, dict) else ""
            reply, ok = self._dispatch(message)
            return reply
        finally:
            audit.append(
                self.log_path,
                {"method": name, "tool": tool, "ok": ok, "ms": round((time.perf_counter() - started) * 1000)},
            )

    def _admit(self, method, path, head, read_body):
        if path.split("?", 1)[0] != ENDPOINT:
            return _error(404, "not found")
        if method != "POST":
            return _error(405, "method not allowed", (("Allow", "POST"),))
        if refused := self.local(head) or self.known(head):
            return refused
        body = self.body(head, read_body)
        if isinstance(body, Reply):
            return body
        try:
            message = json.loads(body)
        except ValueError:
            return _json(_rpc_error(None, PARSE_ERROR, "parse error"))
        return message

    def _dispatch(self, message: Any) -> tuple[Reply, bool]:
        if isinstance(message, list):
            return _json(_rpc_error(None, INVALID_REQUEST, "batches are not supported")), False
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _json(_rpc_error(None, INVALID_REQUEST, "invalid request")), False
        if "method" not in message:
            return Reply(202), True
        if "id" not in message:
            return Reply(202), True
        request_id = message["id"]
        method = message["method"]
        if not isinstance(method, str):
            return _json(_rpc_error(request_id, INVALID_REQUEST, "invalid request")), False
        params = message.get("params", {})
        if not isinstance(params, dict):
            return _json(_rpc_error(request_id, INVALID_PARAMS, "params must be an object")), False
        try:
            result = self._method(method, params)
        except RpcError as error:
            return _json(_rpc_error(request_id, error.code, str(error))), False
        except Exception:
            return _json(_rpc_error(request_id, INTERNAL, "internal error")), False
        return _json({"jsonrpc": "2.0", "id": request_id, "result": result}), True

    def _method(self, method: str, params: dict) -> dict:
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in ACCEPTED_VERSIONS else PROTOCOL_VERSION
            return {
                "protocolVersion": version,
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "mrelay", "version": SERVER_VERSION},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.tool_list()}
        if method == "tools/call":
            return self._call(params)
        if method == "resources/list":
            return {"resources": self.resource_list()}
        if method == "resources/read":
            return {"contents": [self.resource_read(params.get("uri"))]}
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def tool_list(self) -> list[dict]:
        if self.core is None:
            return self._schemas()
        return [*FINDERS, *(t for t in self._schemas() if t["name"] in self.core)]

    def _find(self, query: Any) -> dict:
        """Schemas of the best matches, so a long tail of tools costs nothing until it is needed."""
        terms = str(query).casefold().split()
        ranked = []
        for tool in self._schemas():
            label = self.registry.get(tool["name"]).label
            name, text = f"{tool['name']} {label}".casefold(), tool["description"].casefold()
            score = sum(3 if t in name else 1 if t in text else 0 for t in terms)
            if score:
                ranked.append((-score, tool["name"], tool))
        found = [tool for _score, _name, tool in sorted(ranked, key=lambda r: r[:2])[:8]]
        payload = (
            {"tools": found}
            if found
            else {"modules": sorted({t["name"].split(".")[0] for t in self._schemas()})}
        )
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": False,
        }

    def _schemas(self) -> list[dict]:
        tools = []
        for schema in self.registry.tool_schemas():
            effect = self.registry.get(schema["name"]).effect
            note = f"（副作用：{NOTES[effect]}）"
            tools.append({**schema, "description": schema["description"] + note})
        return tools

    def _call(self, params: dict) -> dict:
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise RpcError(INVALID_PARAMS, "tools/call needs a name and object arguments")
        if name == "tools.find":
            return self._find(arguments.get("query", ""))
        if name == "tools.call":
            name, arguments = arguments.get("name"), arguments.get("arguments", {})
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return _tool_text(False, "tools.call 需要 name 和对象形式的 arguments")
        if name not in {t["name"] for t in self.registry.tool_schemas()}:
            return _tool_text(False, f"unknown tool: {name}")
        try:
            if name == "builtin.run" and self.presenter is not None:
                result = self.presenter(arguments, lambda n, a: self.executor(lambda: self._run(n, a)))
            else:
                result = self.executor(lambda: self._run(name, arguments))
        except TimeoutError:
            return _tool_text(False, "执行超时：Blender 主线程没有在时限内响应")
        except Exception:
            return _tool_text(False, "内部错误")
        content = [{"type": "text", "text": json.dumps(_payload(result), ensure_ascii=False)}]
        # An operation's "picture" is meant to be looked at; a path alone would leave the agent blind.
        shown = (
            result.outputs.get(IMAGE_OUTPUTS.get(name, "picture")) if result.ok and result.outputs else None
        )
        if isinstance(shown, str):
            image = self._image(shown)
            if image is not None:
                content.insert(0, {"type": "image", "data": image, "mimeType": "image/png"})
        return {"content": content, "isError": not result.ok}

    def _run(self, name: str, arguments: dict) -> Result:
        scope = self.scope()
        return self.registry.invoke(
            name,
            arguments,
            scope.context,
            actor="mcp",
            log_path=self.runs_path,
            project_root=self.root,
            tier=scope.tier,
            sandboxed=scope.sandboxed,
        )

    def _image(self, relative: str) -> str | None:
        if not relative:
            return None
        path = inside(self.root / relative, self.root)
        if path.suffix.lower() != ".png" or not path.is_file():
            return None
        data = path.read_bytes()
        return base64.b64encode(data).decode("ascii")

    def resource_list(self) -> list[dict]:
        out = []
        agent = self._agent_file()
        if agent is not None:
            out.append({"uri": AGENT_URI, "name": "AGENT.md", "mimeType": "text/markdown"})
        for name, folder in self._skill_dirs().items():
            for path in self._skill_files(folder):
                rel = path.relative_to(folder).as_posix()
                out.append({"uri": f"skill://{name}/{rel}", "name": path.name, "mimeType": "text/markdown"})
        return out

    def resource_read(self, uri: Any) -> dict:
        if not isinstance(uri, str):
            raise RpcError(INVALID_PARAMS, "unknown resource")
        if uri == AGENT_URI:
            target = self._agent_file()
            if target is None:
                raise RpcError(INVALID_PARAMS, "unknown resource")
        elif uri.startswith("skill://"):
            name, _, rel = uri[len("skill://") :].partition("/")
            folder = self._skill_dirs().get(name)
            if folder is None or not rel:
                raise RpcError(INVALID_PARAMS, "unknown resource")
            target = folder / rel
            if not _readable(target, folder):
                raise RpcError(INVALID_PARAMS, "unknown resource")
        else:
            raise RpcError(INVALID_PARAMS, "unknown resource")
        return {"uri": uri, "mimeType": "text/markdown", "text": target.read_text(encoding="utf-8")}

    def _agent_file(self) -> Path | None:
        path = self.root / ".mrelay" / "AGENT.md"
        return path if _readable(path, self.root / ".mrelay") else None

    def _skill_dirs(self) -> dict[str, Path]:
        """Bundled skills first; a project skill with the same name replaces the bundled one."""
        found: dict[str, Path] = {}
        for base in (self.skills_root, self.root / ".mrelay" / "skills"):
            if base is None or not base.is_dir() or base.is_symlink():
                continue
            for skill in sorted(p for p in base.iterdir() if p.is_dir() and not p.is_symlink()):
                if (skill / "SKILL.md").is_file():
                    found[skill.name] = skill
        return found

    @staticmethod
    def _skill_files(folder: Path) -> list[Path]:
        return sorted(
            p for p in folder.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix in (".md", ".txt")
        )


AGENT_URI = "agent://AGENT.md"


def _readable(path: Path, base: Path) -> bool:
    """A regular, non-link file under `base`, small enough to return whole."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        return path.resolve().is_relative_to(base.resolve()) and path.stat().st_size <= MAX_RESOURCE
    except OSError:
        return False


def _rpc_error(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_text(ok: bool, text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": not ok}


def _payload(result: Result) -> dict:
    return {"ok": result.ok, "message": result.message, **result.outputs}


class _Handler(BaseHTTPRequestHandler):
    server_version = "MRelay"
    sys_version = ""

    def _serve(self) -> None:
        gateway: Gateway = self.server.gateway  # type: ignore[attr-defined]

        body_read = False

        def read_body(size: int) -> bytes:
            nonlocal body_read
            body_read = True
            return self.rfile.read(size)

        reply = gateway.handle(self.command, self.path, self.headers, read_body)
        self.send_response(reply.status)
        for key, value in reply.headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(reply.body)))
        self.end_headers()
        if reply.body:
            self.wfile.write(reply.body)
        if not body_read:
            self._drain()

    def _drain(self) -> None:
        """Discard what a refused client is still sending, within a size and time limit.

        Closing with unread data resets the connection, and the client loses the reply.
        """
        deadline, left = time.monotonic() + DRAIN_SECONDS, MAX_BODY
        with contextlib.suppress(OSError):
            while left > 0 and (wait := deadline - time.monotonic()) > 0:
                self.connection.settimeout(wait)
                chunk = self.connection.recv(min(left, 1 << 16))
                if not chunk:
                    return
                left -= len(chunk)

    do_POST = _serve
    do_GET = _serve

    def log_message(self, format, *args):
        return


class _Httpd(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


class Ingress:
    """Binds 127.0.0.1, serves the gateway, and owns the descriptor file until stop().

    Without `described` no file is written; the one who starts it passes the address on."""

    def __init__(self, gateway: Door, *, name: str = "mrelay-mcp", path: str = ENDPOINT, described=True):
        self.gateway = gateway
        self.name, self.path, self.described = name, path, described
        self._httpd: _Httpd | None = None
        self._thread: threading.Thread | None = None
        self._descriptor: Path | None = None

    @property
    def running(self) -> bool:
        return self._httpd is not None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1] if self._httpd else 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{self.path}"

    def start(self, port: int = 0) -> str:
        if self._httpd is not None:
            raise RuntimeError("the service is already running")
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        httpd = _Httpd(("127.0.0.1", port), _Handler)
        httpd.gateway = self.gateway  # type: ignore[attr-defined]
        token = secrets.token_hex(32)
        self.gateway.arm(token, httpd.server_address[1])
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, name=self.name, daemon=True
        )
        self._thread.start()
        if self.described:
            self._descriptor = self.gateway.root / DESCRIPTOR
            _write_descriptor(self._descriptor, self.url, token)
        return self.url

    def stop(self) -> None:
        httpd, self._httpd = self._httpd, None
        if httpd is None:
            return
        httpd.shutdown()
        httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._thread = None
        self.gateway.arm("", 0)
        if self._descriptor is not None:
            self._descriptor.unlink(missing_ok=True)
            self._descriptor = None


def _write_descriptor(path: Path, url: str, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.unlink(missing_ok=True)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"url": url, "token": token}, stream)
    with contextlib.suppress(OSError):  # best effort on Windows
        os.chmod(temp, 0o600)
    os.replace(temp, path)
