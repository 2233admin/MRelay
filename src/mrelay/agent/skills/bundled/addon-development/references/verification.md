<!-- SPDX-License-Identifier: GPL-3.0-only | Tripo InfHeartOS/src/studio/agent/bundled_skills/addon-development/references/verification.md | MRelay 2026-12-14: reference only, adapted to manual verification -->
# Manual verification recipes

MRelay does not load or reload add-ons. The user runs these checks in Blender after installing a change. Keep each snippet short: it runs on Blender's main thread and freezes the UI until it returns.

## Match the installed module to the workspace

Run in Blender's Python console before editing, so the edits target the files Blender actually loads:

```python
import addon_utils

needle = "my_tool"  # part of the module name or path
for mod in addon_utils.modules():
    name = mod.__name__
    if needle in name or needle in (mod.__file__ or ""):
        default, enabled = addon_utils.check(name)
        print(name, "| enabled:", enabled, "|", mod.__file__)
```

If the file is outside the project folder, agree with the user on a copy step before each test, and state which copy is in effect.

## Install and enable a legacy add-on

```python
import bpy, addon_utils

target = bpy.utils.user_resource("SCRIPTS", path="addons", create=True)
print(target)  # copy the add-on folder here, then:
addon_utils.enable("my_tool", default_set=True, persistent=True)
```

For an extension zip, use Preferences, Get Extensions, Install from Disk.

## Check registration

```python
import bpy

ok = []
ok.append(("operator", hasattr(bpy.types, "OBJECT_OT_mytool_run")))
ok.append(("panel", hasattr(bpy.types, "VIEW3D_PT_mytool")))
ok.append(("scene prop", hasattr(bpy.types.Scene, "mytool")))
print(ok)
```

After disabling and re-enabling the add-on, the same check must still pass, and the classes must not appear twice.

## Run an operator safely

```python
import bpy

op = bpy.ops.object.mytool_run
print("poll:", op.poll())
if op.poll():
    result = op()
    print("result:", result)
```

Run mutating operators only on a throwaway datablock or in a headless Blender session, never on the working file.

## Headless smoke test

Scene-independent or destructive tests belong in a subprocess. Get the binary path first:

```python
import bpy

print(bpy.app.binary_path)
```

Then, in a shell, from the add-on's parent folder:

```
"<binary_path>" -b --factory-startup --python tests/smoke.py --python-exit-code 1
```

- `-b` runs in the background, `--factory-startup` ignores user preferences and add-ons, and `--python-exit-code 1` makes an unhandled exception fail the command.
- Inside the script, add the parent folder to `sys.path` and enable the add-on from its source location.
- Assert with plain `assert` or `sys.exit(1)`, and print the evidence so the output shows what was checked.

## Reading errors

- Read a traceback bottom-up. The first frame inside the add-on's own files is usually the fix site.
- "Already registered" or "missing bl_rna" usually means `unregister()` did not clean up. See pitfall 10 in `api-pitfalls.md`.
