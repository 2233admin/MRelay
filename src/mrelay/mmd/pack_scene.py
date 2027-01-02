# SPDX-License-Identifier: GPL-3.0-only
"""Run only inside a fresh background Blender to supply factory workspace data."""

import sys

import bpy


def main():
    source, output = sys.argv[sys.argv.index("--") + 1 :]
    with bpy.data.libraries.load(source, link=False) as (available, append):
        append.scenes = list(available.scenes)
    scene = append.scenes[0]
    previous = list(bpy.data.scenes)
    bpy.context.window.scene = scene
    for item in previous:
        if item != scene:
            bpy.data.scenes.remove(item)
    bpy.data.orphans_purge(do_recursive=True)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_location = (0, 0, 0.75)
            area.spaces.active.region_3d.view_distance = 3.2
    result = bpy.ops.wm.save_as_mainfile(filepath=output, check_existing=False, compress=True)
    if "FINISHED" not in result:
        raise RuntimeError("Cannot save native file")


if __name__ == "__main__" and bpy.app.background:
    main()
