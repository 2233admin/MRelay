# SPDX-License-Identifier: GPL-3.0-only
"""Attach to one running Blender bridge. No application launch or script execution."""

import argparse
import base64
import importlib
import json
import platform
import sys
import types
from pathlib import Path


def attach(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError("Expected a running Blender PID")
    package = Path(__file__).resolve().parents[1] / "src/mrelay"
    root = package / "infheart/native/mcp"
    # Load the stdio transport without importing the Blender add-on entry point.
    pkg = types.ModuleType("_mrelay_live")
    pkg.__path__ = [str(root)]
    sys.modules[pkg.__name__] = pkg
    client = importlib.import_module(pkg.__name__ + ".client")
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    suffix = ".exe" if system == "windows" else ""
    exe = package / "bin" / f"{system}-{arch}" / f"rust-blender-mcp{suffix}"
    return client.MCPServerProcess(
        "Live review", str(exe), ("--pid", str(pid), "--exec", "off", "--read-only")
    )


def request(client, op, args):
    if op not in ("scene", "inspect", "look", "measure") or not isinstance(args, dict):
        raise ValueError("Use scene, inspect, look or measure with an argument object")
    if "instance" in args:
        raise ValueError("The session is pinned to a single Blender PID")
    result = client.call_tool(op, args, timeout=30)
    if result.is_error:
        raise RuntimeError(result.text)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--out", type=Path, help="New folder for images, never overwritten")
    parser.add_argument("requests", nargs="*", help="JSON objects with op and args, one per argument")
    args = parser.parse_args()
    jobs = [json.loads(item) for item in args.requests] or [dict(op="scene")]
    client = attach(args.pid)
    try:
        client.start(8)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
        for index, job in enumerate(jobs):
            res = request(client, job["op"], job.get("args", {}))
            print(res.text)
            if res.images and not args.out:
                raise ValueError("Supply --out for image results")
            for part, image in enumerate(res.images):
                data = base64.b64decode(image.data, validate=True)
                extension = "png" if data.startswith(b"\x89PNG") else "jpg"
                path = args.out / f"{index:02d}-{part:02d}.{extension}"
                path.write_bytes(data)
                print(path)
    finally:
        client.stop()


if __name__ == "__main__":
    main()
