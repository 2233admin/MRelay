# SPDX-License-Identifier: GPL-3.0-only
"""Which libraries and models from outside are there, without a window.

python tools/external.py                      what there is, whose it is, whether it can be used
python tools/external.py --fetch 深度          download one (pinned file, checked) into ~/.mrelay/tools
python tools/external.py --fetch ONNX --pinned take that one from now on, though you gave a copy of your own
python tools/external.py --use ONNX D:/my-env  take the copy you already have

The same as the operations vision.tools, vision.fetch and vision.use. The last one says which program will
run later, so no agent can call it from inside Blender; whoever sits at this command line may.
"""

import argparse
import json
import sys
import time

import bpy  # isort: skip  the module brings addon_utils along
import steps


def main(argv):
    parser = argparse.ArgumentParser(prog="external.py", description=__doc__.split("\n")[0])
    parser.add_argument("--fetch", metavar="NAME")
    parser.add_argument("--pinned", action="store_true")
    parser.add_argument("--use", nargs=2, metavar=("NAME", "FOLDER"))
    args = parser.parse_args(argv)
    if args.fetch:
        bpy.context.preferences.system.use_online_access = True  # this is what was just asked for
    name = steps.load()
    registry, kit = sys.modules[name + ".core.ops"].REGISTRY, sys.modules[name + ".vision.kit"]
    asked = [("vision.tools", {})]
    if args.fetch:
        asked.insert(0, ("vision.fetch", {"name": args.fetch, "pinned": args.pinned}))
    if args.use:
        asked.insert(0, ("vision.use", dict(zip(("name", "folder"), args.use, strict=True))))
    for ident, values in asked:
        got = registry.invoke(ident, values, bpy.context, actor="human")
        while ident == "vision.fetch" and got.ok and kit.busy(args.fetch):  # it ends when this program ends
            time.sleep(1)
            got = registry.invoke(ident, values, bpy.context, actor="human")
        print(json.dumps({"op": ident, "ok": got.ok, "said": got.message}, ensure_ascii=False), flush=True)
        if not got.ok:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
