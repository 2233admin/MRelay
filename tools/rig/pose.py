# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""摆几个姿势存出来看：python pose.py 绑.blend 姿势.json 出到哪个文件夹

姿势.json：{"举手": {"upperarm_l": [0, -60, 0], "skirt_*_0": [10, 0, 0]}}，
绕世界的 X、Y、Z 转多少度，名字可以带 *。"""

import fnmatch
import json
import os
import sys

import bpy
from mathutils import Euler, Matrix


def put(rig, turns):
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
        for tie in bone.constraints:  # the controls would hold every bone where they are
            tie.mute = True
    bpy.context.view_layer.update()
    for bone in [b for b in rig.data.bones]:  # parents come before their children
        for want, turn in turns.items():
            if bone.name == want or (fnmatch.fnmatch(bone.name, want) and "_twist_" not in bone.name):
                pose = rig.pose.bones[bone.name]
                at = Matrix.Translation(pose.head)
                spin = Euler([v * 3.14159265 / 180 for v in turn]).to_matrix().to_4x4()
                pose.matrix = at @ spin @ at.inverted() @ pose.matrix
                bpy.context.view_layer.update()


def main(path, poses, folder):
    with open(poses, encoding="utf8") as file:
        poses = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    os.makedirs(folder, exist_ok=True)
    rig = bpy.data.objects["骨架"]
    for name, turns in poses.items():
        lost = [w for w in turns if not any(fnmatch.fnmatch(b.name, w) for b in rig.data.bones)]
        assert not lost, f"没有这些骨头：{lost}"
        put(rig, turns)
        out = os.path.join(os.path.abspath(folder), name + ".blend")
        bpy.ops.wm.save_as_mainfile(filepath=out, copy=True, compress=False)
        print("@", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
