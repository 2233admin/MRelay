"""Serve the conversation's existing loopback MCP endpoint to a stdio-only ACP agent."""
from __future__ import annotations

from contextlib import closing, suppress
from http.client import HTTPConnection, HTTPException
import json
import os
import sys


def main() -> None:
    port = int(os.environ["IHO_SCENE_PORT"])
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "Authorization": "Bearer " + os.environ["IHO_SCENE_TOKEN"]}
    try:
        for line in sys.stdin.buffer:
            frame = json.loads(line)
            with closing(HTTPConnection("127.0.0.1", port, timeout=135)) as connection:
                connection.request("POST", "/mcp", body=line, headers=headers)
                response = connection.getresponse()
                body = response.read()
                if frame.get("method") == "initialize" and response.status == 200:
                    session_id = response.getheader("Mcp-Session-Id")
                    if session_id:
                        headers["Mcp-Session-Id"] = session_id
                        headers["MCP-Protocol-Version"] = json.loads(body)["result"]["protocolVersion"]
                if "id" not in frame:
                    continue
                if response.status != 200:
                    body = json.dumps({"jsonrpc": "2.0", "id": frame["id"], "error": {
                        "code": -32603, "message": f"Blender scene endpoint returned HTTP {response.status}"}}).encode()
                sys.stdout.buffer.write(body.rstrip() + b"\n")
                sys.stdout.buffer.flush()
    finally:
        if "Mcp-Session-Id" in headers:
            with suppress(OSError, HTTPException), closing(HTTPConnection("127.0.0.1", port, timeout=2)) as connection:
                connection.request("DELETE", "/mcp", headers=headers)
                connection.getresponse().read()


if __name__ == "__main__":
    main()
