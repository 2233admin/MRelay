# SPDX-License-Identifier: GPL-3.0-only
"""Minimal MCP client over the stdio proxy. Counts calls and characters."""

import json
import subprocess
import sys
from pathlib import Path

PROXY = Path(__file__).resolve().parents[2] / "src" / "mrelay" / "agent" / "mcp_proxy.py"


class Client:
    def __init__(self, project):
        command = [sys.executable, str(PROXY), "--project", str(project)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")
        self.calls = self.errors = self.sent = self.received = 0
        info = {"name": "ablation", "version": "1"}
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": info})
        self.process.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')

    def request(self, method, params):
        text = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, ensure_ascii=False)
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        self.sent, self.received = self.sent + len(text), self.received + len(reply)
        return json.loads(reply)

    def call(self, name, /, **arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments}).get("result", {})
        failed = result.get("isError", True)
        self.calls, self.errors = self.calls + 1, self.errors + bool(failed)
        text = " ".join(c.get("text", "<image>") for c in result.get("content", []))
        print("失败" if failed else "通过", name, text[:300])
        return result
