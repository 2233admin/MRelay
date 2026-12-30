# SPDX-License-Identifier: GPL-3.0-only
"""Run MRelay operations on a .blend one after the other without a window, and save what came out.

python tools/steps.py STEPS.json --file IN.blend --save OUT.blend [--project DIR]
blender -b --python tools/steps.py -- STEPS.json --file IN.blend --save OUT.blend

The first way needs a Python with the bpy module, the second one any Blender with the MRelay extension.
STEPS.json (or - for stdin) is a list of steps, each `["groom.cap", {"look": false}]`. Where an operation
asks for JSON text, plain JSON will do. Every step prints one line of JSON: whether it worked, how long it
took, what it said and what it gave back. At the first step that fails, or that works and answers "passed":
false as groom.versus does, the run ends with exit code 1 and nothing is saved. --keep-going goes on past a
"passed": false, never past a step that failed. `--list groom.` prints what there is to call.

For a whole conversation with one open file, use tools/headless.py and the MCP proxy.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy  # isort: skip  the module brings addon_utils along
import addon_utils


def load():
    """The installed extension, else this checkout."""
    for name in bpy.context.preferences.addons.keys():  # noqa: SIM118  iterating gives add-ons, not names
        if name.rsplit(".", 1)[-1] == "mrelay":
            return name
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("MRelay 加载失败")
    return "mrelay"


def plain(op, values):
    """Lists and objects written out as the text the operation takes."""
    text = {p.name for p in op.params if p.kind == "str"}
    return {
        k: json.dumps(v, ensure_ascii=False) if k in text and isinstance(v, list | dict | bool) else v
        for k, v in values.items()
    }


def read(path):
    text = sys.stdin.read() if path == "-" else Path(path).read_text("utf-8")
    steps = json.loads(text)
    if not isinstance(steps, list):
        raise SystemExit('步骤写成 [["groom.cap", {}], ["groom.cut", {"cuts": {...}}]]')
    out = []
    for n, step in enumerate(steps, 1):
        step = [step] if isinstance(step, str) else step
        if not isinstance(step, list) or not step or not isinstance(step[0], str) or len(step) > 2:
            raise SystemExit(f"第 {n} 步写成 [命令, {{参数}}]")
        out.append((step[0], step[1] if len(step) > 1 else {}))
    return out


def main(argv):
    parser = argparse.ArgumentParser(prog="steps.py", description=__doc__.split("\n")[0])
    parser.add_argument("steps", nargs="?", help="JSON file, or - for stdin")
    parser.add_argument("--file", type=Path, help="the .blend to begin with")
    parser.add_argument("--save", type=Path, help="where to save the result")
    parser.add_argument("--project", type=Path, help="project folder; the one of --file if it is not given")
    parser.add_argument("--tier", default="自动执行", choices=("需确认", "自动执行", "完全访问"))
    parser.add_argument("--keep-going", action="store_true", help='go on past "passed": false')
    parser.add_argument("--list", metavar="PREFIX", help="print the operations that begin like this")
    args = parser.parse_args(argv)
    if not args.steps and args.list is None:
        parser.error("STEPS.json is missing")
    steps = read(args.steps) if args.steps else []
    sys.stdout.flush()
    # what Blender and the add-ons print, up to the very end, is no answer: it goes where errors go
    said = open(os.dup(1), "w", encoding="utf-8")  # noqa: SIM115  open until the process ends
    os.dup2(2, 1)
    if args.file:
        bpy.ops.wm.open_mainfile(filepath=str(args.file.resolve()), load_ui=False)
    name = load()
    registry = sys.modules[name + ".core.ops"].REGISTRY
    project = (args.project or (args.file.parent if args.file else Path.cwd())).resolve()
    bpy.context.preferences.addons[name].preferences.project_root = str(project)

    def tell(row):
        print(json.dumps(row, ensure_ascii=False, default=str), file=said, flush=True)

    if args.list is not None:
        for op in registry.all():
            if op.id.startswith(args.list) and op.agent:
                params = {p.name: p.label for p in op.params}
                tell({"op": op.id, "does": op.description, "params": params})
    for n, (ident, values) in enumerate(steps, 1):
        begin = time.perf_counter()
        try:
            values = plain(registry.get(ident), values)
        except KeyError:
            raise SystemExit(f"第 {n} 步：没有 {ident} 这条命令，用 --list 看有哪些") from None
        got = registry.invoke(
            ident,
            values,
            bpy.context,
            actor="agent",
            tier=args.tier,
            project_root=project,
            log_path=project / ".mrelay" / "runs.jsonl",
        )
        seconds = round(time.perf_counter() - begin, 1)
        row = {"step": n, "op": ident, "ok": got.ok, "seconds": seconds, "said": got.message}
        tell(row | {"outputs": got.outputs or {}})
        passed = args.keep_going or (got.outputs or {}).get("passed") is not False
        if not (got.ok and passed):
            return 1
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()), copy=True)
    return 0


if __name__ == "__main__":
    try:
        code = main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])
    except Exception:  # Blender prints what a script raises and ends with 0 all the same
        traceback.print_exc()
        code = 1
    sys.exit(code)
