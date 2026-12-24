# SPDX-License-Identifier: GPL-3.0-only
"""Same calls over the Python proxy and the Rust channel, both into one headless Blender.

python evals/latency/bench.py --blender PATH
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Client:
    def __init__(self, command, env=None):
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env={**os.environ, **(env or {})}
        )
        info = {"name": "bench", "version": "1"}
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": info})
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.id = 1

    def _write(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def request(self, method, params):
        self.id = getattr(self, "id", 0) + 1
        self._write({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params})
        while True:
            reply = json.loads(self.process.stdout.readline())
            if reply.get("id") == self.id:
                return reply

    def call(self, name, arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments}).get("result", {})
        if result.get("isError", True):
            raise RuntimeError(f"{name}: {result}")
        return result

    def timed(self, name, arguments, times=30, before=lambda: None):
        took = []
        for _ in range(times):
            before()
            began = time.perf_counter()
            self.call(name, arguments)
            took.append((time.perf_counter() - began) * 1000)
        return round(statistics.median(took), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", required=True)
    args = parser.parse_args()
    project = Path(tempfile.mkdtemp())
    script = [args.blender, "-b", "--python", str(ROOT / "tools/headless.py"), "--", "--project", str(project)]
    blender = subprocess.Popen([*script, "--allow-edits"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in blender.stdout:
        if "MRELAY_READY" in line:
            break
        if "Error" in line or "Traceback" in line:
            print(line, end="")
    import threading

    threading.Thread(target=blender.stdout.read, daemon=True).start()
    steps = [{"op": "mesh.primitive_cube_add", "args": {"size": 1, "location": [i, 0, 0]}} for i in range(20)]
    cubes = [
        {"op": "object", "args": {"action": "create", "kind": "cube", "location": [i, 0, 0]}} for i in range(20)
    ]
    build = {"steps": json.dumps(steps)}
    python = Client([sys.executable, str(ROOT / "src/mrelay/agent/mcp_proxy.py"), "--project", str(project)])
    sys.path.insert(0, str(ROOT / "tools"))
    server = next((ROOT / "src/mrelay/bin").glob("*/rust-blender-mcp*"))
    rust = Client([str(server), "--pid", str(blender.pid)])

    def clear():
        rust.call("object", {"action": "delete", "objects": ["*"]})

    rows = {
        "读场景": (("scene.context", {}), ("mrelay", {"op": "scene.context"}), ("scene", {})),
        "建 20 个方块": (
            ("builtin.run", build),
            ("mrelay", {"op": "builtin.run", "args": build}),
            ("batch", {"steps": cubes}),
        ),
    }  # fmt: skip
    print("毫秒，中位数 | Python 代理 | Rust 调 MRelay | Rust 自带工具")
    for label, (old, host, own) in rows.items():
        times, before = (30, lambda: None) if label == "读场景" else (8, clear)
        took = [c.timed(*call, times, before) for c, call in ((python, old), (rust, host), (rust, own))]
        print(label, *took, sep=" | ", flush=True)
    (project / ".mrelay" / "mcp.json").unlink()
    blender.wait(30)


if __name__ == "__main__":
    main()
