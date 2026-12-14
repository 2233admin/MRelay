# SPDX-License-Identifier: GPL-3.0-only
# Stdio protocol shape follows the retired mrelay_mcp.py; tool list comes from the exported registry schema.
"""Project-scoped MCP stdio server. Never imports Blender and never executes an operation: a call is
validated against the exported tool schema and saved as a proposal for review in Blender."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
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


def serve(root: Path, stdin=sys.stdin.buffer, stdout=sys.stdout.buffer) -> None:
    initialized = False
    negotiated = False
    for line in stdin:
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
    parser.add_argument("--root", type=Path, required=True, help="project folder")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error("--root must be an existing project folder")
    serve(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
