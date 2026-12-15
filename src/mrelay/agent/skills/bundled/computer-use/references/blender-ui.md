<!-- SPDX-License-Identifier: GPL-3.0-only | Tripo InfHeartOS/src/studio/agent/bundled_skills/computer-use/references/blender-ui.md | MRelay 2026-12-14: reference only -->
# Locating Blender UI regions in desktop coordinates

For the user's own reference when clicking through Blender by hand. MRelay does not drive the desktop.

Run this in Blender's Python console to list window, area and region rectangles:

```python
import bpy

for wi, win in enumerate(bpy.context.window_manager.windows):
    print(f"window[{wi}] client={win.width}x{win.height}")
    for area in win.screen.areas:
        print(f"  area {area.type}: x={area.x} y={area.y} w={area.width} h={area.height}")
        for region in area.regions:
            if region.width <= 1 or region.height <= 1:
                continue
            print(f"    region {region.type}: x={region.x} y={region.y} w={region.width} h={region.height}")
```

Key facts about these numbers:

- They are window-local coordinates with the origin at the BOTTOM-LEFT of the window's client area, y growing UPWARD, the opposite of desktop coordinates.
- Blender does not report where its window sits on the screen. Read the window frame from the operating system's window list.

## Convert to desktop coordinates

Let `frame` be the Blender window rectangle (desktop points, top-left origin) and `(ax, ay, aw, ah)` an area rectangle from the output above:

```text
desktop_left = frame.x + ax
desktop_top  = (frame.y + frame.height) - (ay + ah)
center_x     = desktop_left + aw / 2
center_y     = desktop_top + ah / 2
```

Aligning to the frame's bottom edge sidesteps the title-bar height. The offset can still differ by a few points depending on OS decorations and display scale, so check the point by hand once before relying on it.
