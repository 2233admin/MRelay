# SPDX-License-Identifier: GPL-3.0-only
# Stdio protocol shape follows the retired mrelay_mcp.py; tool list comes from the exported registry schema.
"""Project-scoped MCP stdio proxy. Standalone and stdlib-only: run it with any Python 3.13 as
`python mcp_proxy.py --project <dir>`; the Blender copy button points clients at this file.

While Blender runs its MCP service (.mrelay/mcp.json), every JSON-RPC line is relayed to that loopback
endpoint only. When Blender is not reachable, the old behaviour applies: the tool list comes from the
exported schema and a call is saved as a proposal for review in Blender. This file never executes an
operation itself and never imports Blender."""

from __future__ import annotations

import argparse
import http.client  # loopback relay only; see _endpoint
import json
import math
import os
import stat
import sys
import urllib.parse
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DESCRIPTOR_RELATIVE = Path(".mrelay") / "mcp.json"
FORWARD_TIMEOUT = 130
SCHEMA_RELATIVE = Path(".mrelay") / "tool_schemas.json"
PROPOSALS_RELATIVE = Path(".mrelay") / "proposals"
MAX_PROPOSAL_BYTES = 65536
MAX_PROPOSALS = 4096


class Invalid(ValueError):
    pass


def load_tools(root: Path) -> list[dict[str, Any]]:
    path = root / SCHEMA_RELATIVE
    if not path.is_file() or path.is_symlink():
        raise Invalid("tool schema is missing; open the project in Blender once to export it")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("tools"), list):
        raise Invalid("tool schema has an unsupported format")
    return data["tools"]


def _check_value(spec: dict[str, Any], value: Any, name: str) -> None:
    kind = spec.get("type")
    ok = {
        "string": isinstance(value, str),
        "integer": type(value) is int,
        "number": type(value) in (int, float) and math.isfinite(value),
        "boolean": isinstance(value, bool),
    }.get(kind, False)
    if not ok:
        raise Invalid(f"{name}: expected {kind}")
    if "enum" in spec and value not in spec["enum"]:
        raise Invalid(f"{name}: not an allowed value")
    if "minimum" in spec and value < spec["minimum"]:
        raise Invalid(f"{name}: below minimum")
    if "maximum" in spec and value > spec["maximum"]:
        raise Invalid(f"{name}: above maximum")


def check_arguments(schema: dict[str, Any], args: Any) -> None:
    if not isinstance(args, dict):
        raise Invalid("arguments must be an object")
    props = schema.get("properties", {})
    if set(args) - set(props):
        raise Invalid("unknown arguments")
    if set(schema.get("required", [])) - set(args):
        raise Invalid("missing required arguments")
    for key, value in args.items():
        _check_value(props[key], value, key)


def _safe_folder(path: Path) -> Path:
    if path.is_symlink():
        raise Invalid("proposal folder is a link")
    if path.exists() and not stat.S_ISDIR(path.lstat().st_mode):
        raise Invalid("proposal folder is not a directory")
    return path


def queue_proposal(root: Path, name: str, args: dict[str, Any]) -> dict[str, Any]:
    raw = json.dumps({"op": name, "params": args}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(raw) > MAX_PROPOSAL_BYTES:
        raise Invalid("proposal exceeds 65536 bytes")
    folder = _safe_folder(root / PROPOSALS_RELATIVE)
    folder.mkdir(parents=True, exist_ok=True)
    with os.scandir(folder) as entries:
        if sum(1 for _ in entries) >= MAX_PROPOSALS:
            raise Invalid("proposal folder is full; archive older proposals")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}-{uuid.uuid4().hex}.json"
    with path.open("xb") as stream:
        stream.write(raw)
    return {"pending": True, "proposal": path.relative_to(root).as_posix(), "op": name}


def call(root: Path, name: Any, args: Any) -> dict[str, Any]:
    tools = {tool["name"]: tool["inputSchema"] for tool in load_tools(root)}
    if name not in tools:
        raise Invalid("unknown tool")
    check_arguments(tools[name], args)
    return queue_proposal(root, name, args)


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _endpoint(root: Path) -> tuple[int, str] | None:
    path = root / DESCRIPTOR_RELATIVE
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise Invalid("MCP descriptor is unreadable") from exc
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("url"), str)
        or not isinstance(data.get("token"), str)
    ):
        raise Invalid("MCP descriptor has an unsupported format")
    parts = urllib.parse.urlsplit(data["url"])
    if parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path != "/mcp" or parts.port is None:
        raise Invalid("refusing a non-loopback MCP endpoint")
    return parts.port, data["token"]


def _id_of(line: bytes) -> Any:
    try:
        req = json.loads(line)
    except ValueError:
        return None
    return req.get("id") if isinstance(req, dict) else None


def _error_line(line: bytes, message: str) -> bytes:
    body = {"jsonrpc": "2.0", "id": _id_of(line), "error": {"code": -32603, "message": message}}
    return (encode(body) + "\n").encode("utf-8")


def relay(root: Path, line: bytes) -> bytes | None:
    """Forward one JSON-RPC line to a running Blender service. None means Blender is not reachable."""
    try:
        target = _endpoint(root)
    except Invalid as exc:
        return _error_line(line, str(exc))
    if target is None:
        return None
    port, token = target
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=FORWARD_TIMEOUT)
    try:
        conn.connect()
    except OSError:
        return None
    try:
        conn.request(
            "POST",
            "/mcp",
            body=line,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        resp = conn.getresponse()
        status, body = resp.status, resp.read()
    except OSError:
        return _error_line(line, "Blender 服务无响应")
    finally:
        conn.close()
    if status == 202:
        return b""
    if status == 200:
        return body.rstrip(b"\r\n") + b"\n"
    return _error_line(line, f"Blender 服务拒绝请求（{status}）")


def serve(root: Path, stdin=sys.stdin.buffer, stdout=sys.stdout.buffer) -> None:
    initialized = False
    negotiated = False
    for line in stdin:
        if not line.strip():
            continue
        relayed = relay(root, line)
        if relayed is not None:
            stdout.write(relayed)
            stdout.flush()
            continue
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": None}
        try:
            req = json.loads(line)
            if (
                not isinstance(req, dict)
                or req.get("jsonrpc") != "2.0"
                or not isinstance(req.get("method"), str)
            ):
                raise Invalid("invalid request")
            method, params = req["method"], req.get("params", {})
            if "id" not in req:
                if method == "notifications/initialized" and negotiated:
                    initialized = True
                continue
            reply["id"] = req["id"]
            if not isinstance(params, dict):
                reply["error"] = {"code": -32602, "message": "Invalid params"}
            elif method == "initialize":
                version = params.get("protocolVersion")
                reply["result"] = {
                    "protocolVersion": version if version in VERSIONS else VERSIONS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mrelay", "version": "0.2.0"},
                }
                negotiated = True
            elif method == "ping":
                reply["result"] = {}
            elif not initialized:
                reply["error"] = {"code": -32002, "message": "Server not initialized"}
            elif method == "tools/list":
                reply["result"] = {"tools": load_tools(root)}
            elif method == "tools/call":
                try:
                    payload = call(root, params.get("name"), params.get("arguments", {}))
                    reply["result"] = {
                        "content": [{"type": "text", "text": encode(payload)}],
                        "isError": False,
                    }
                except Invalid as exc:
                    reply["result"] = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
                except (OSError, ValueError, TypeError, KeyError):
                    reply["result"] = {
                        "content": [{"type": "text", "text": "项目数据不可用，请检查目录"}],
                        "isError": True,
                    }
            else:
                reply["error"] = {"code": -32601, "message": "Method not found"}
        except Invalid:
            reply["error"] = {"code": -32600, "message": "Invalid request"}
        except ValueError:
            reply["error"] = {"code": -32700, "message": "Parse error"}
        stdout.write((encode(reply) + "\n").encode("utf-8", "backslashreplace"))
        stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", "--root", dest="root", type=Path, required=True, help="project folder")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error("--project must be an existing project folder")
    serve(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
