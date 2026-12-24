# SPDX-License-Identifier: GPL-3.0-only
"""Serve MRelay to an external agent from a Blender without a window.

blender -b [FILE.blend] --python tools/headless.py -- --project DIR [--allow-edits] [--save FILE.blend]

Install the MRelay extension first; it brings the wheels the backend needs.

Then point the MCP client at `mcp_proxy.py --project DIR`. Without --allow-edits the agent can only read;
Ctrl+C or deleting DIR/.mrelay/mcp.json stops the service.
"""

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import addon_utils
import bpy


def load():
    """The installed extension, else this checkout."""
    for name in bpy.context.preferences.addons.keys():  # noqa: SIM118  iterating gives add-ons, not names
        if name.rsplit(".", 1)[-1] == "mrelay":
            return name
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("MRelay 加载失败")
    if sys.modules["mrelay"]._infheart is None:
        raise SystemExit("Studio 未加载，建模步骤不可用。请先安装 MRelay 扩展，再运行本脚本")
    return "mrelay"


def main():
    parser = argparse.ArgumentParser(prog="headless.py", description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--allow-edits", action="store_true", help="let the agent edit and write files")
    parser.add_argument("--save", type=Path, help="save the scene here when the service stops")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    args.project.mkdir(parents=True, exist_ok=True)

    name = load()
    settings = bpy.context.preferences.addons[name].preferences
    settings.project_root = str(args.project.resolve())
    settings.permission_tier = "自动执行" if args.allow_edits else "需确认"
    settings.mcp_enabled = True
    mcp_ops = sys.modules[name + ".agent.mcp_ops"]
    registry = sys.modules[name + ".core.ops"].REGISTRY
    context = SimpleNamespace(scene=bpy.context.scene, window=None)
    log = args.project / ".mrelay" / "runs.jsonl"
    result = registry.invoke("mcp.start", {}, context, actor="human", log_path=log)
    if not result.ok:
        raise SystemExit(result.message)
    print("MRELAY_READY", args.project.resolve(), flush=True)

    # Background Blender has no event loop, so nothing else runs the queued tool calls.
    descriptor = args.project / ".mrelay" / "mcp.json"
    try:
        while descriptor.exists():
            mcp_ops._runner.drain()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        mcp_ops.shutdown()
        if args.save:
            bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()))


main()
