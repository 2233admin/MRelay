# SPDX-License-Identifier: GPL-3.0-only
"""bash py.sh op.py STEPS.json OUT.blend [IN.blend]

Runs operations, [["operation", {parameters}], ...], one after another and saves the scene. Without arguments it
lists the operations and their parameters."""

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
told = json.loads((HERE / "tool" / "given.json").read_text("utf-8"))
os.environ["MRELAY_WITHOUT"] = ",".join(told["without"])
sys.path.insert(0, str(HERE / "tool"))

import bpy  # noqa: E402, I001  before addon_utils, which comes with it
import addon_utils  # noqa: E402

start = sys.argv[3] if len(sys.argv) > 3 else None
if start:
    bpy.ops.wm.open_mainfile(filepath=str(Path(start).resolve()))
else:
    bpy.ops.wm.read_homefile(use_empty=True)
from mrelay.blender import prefs  # noqa: E402

prefs.session_root = HERE
addon_utils.enable("mrelay", default_set=True, handle_error=None)
prefs.session_root = HERE
from mrelay.core.ops import REGISTRY  # noqa: E402

if len(sys.argv) < 3:
    for name in told["operations"]:
        op = REGISTRY.get(name)
        print(f"{name}  {json.dumps(op.tool_schema()['inputSchema']['properties'], ensure_ascii=False)}")
    sys.exit()
good = True
for name, asked in json.loads(Path(sys.argv[1]).read_text("utf-8")):
    if name not in told["operations"]:
        print("==", name, "is not here; there are", ", ".join(told["operations"]))
        good = False
        break
    began = time.time()
    asked = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in asked.items()}
    said = REGISTRY.invoke(name, asked, bpy.context, actor="human", log_path=HERE / "tool" / "log.jsonl")
    print("==", name, said.ok, f"{time.time() - began:.1f}s", str(said.message)[:3000], flush=True)
    print(json.dumps(said.outputs, ensure_ascii=False, default=str)[:3000], flush=True)
    good = said.ok
    if not good:
        break
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[2]).resolve()))
sys.exit(not good)
