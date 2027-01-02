# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""验收用的两件事：给每个零件按一个手印；每一版都从同样的机位拍同一套检查片。

python sheet.py prints 角色.blend 手印.json
python sheet.py shoot  角色.blend 文件夹 [一格多少像素]
python sheet.py ring   角色.blend 毛病.json      检查说了位置的毛病，凑近拍，圈出来

检查片：上色和灰模各转一圈，再摆几个容易穿帮的动作。机位由程序定，不由动手的人挑角度。
"""

import hashlib
import json
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

SPOT = re.compile(r"\((-?\d+\.\d+)、(-?\d+\.\d+)、(-?\d+\.\d+)\)")
ROUND = 0, 45, 90, 135, 180, 225, 270, 315
POSES = {  # 角度绕世界的 X、Y、Z
    "抬手": {"upperarm_l": (0, -60, 0), "upperarm_r": (0, 60, 0)},
    "弯肘": {
        "upperarm_l": (-40, 0, 0), "upperarm_r": (-40, 0, 0),
        "lowerarm_l": (-70, 0, 0), "lowerarm_r": (-70, 0, 0),
    },
    "抬腿": {"thigh_l": (-60, 0, 0), "calf_l": (60, 0, 0)},
    "扭头": {"head": (0, 0, 40)},
    "弯腰": {"spine_01": (15, 0, 0), "spine_02": (15, 0, 0), "spine_03": (10, 0, 0)},
}  # fmt: skip


def seen():
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]


def prints(path):
    """{零件: 手印}：点的位置、面、权重、颜色和用的贴图，有一样变了手印就变。"""
    out = {}
    for o in seen():
        h, mesh = hashlib.sha256(), o.data
        at = np.empty(len(mesh.vertices) * 3, "f")
        mesh.vertices.foreach_get("co", at)
        corner = np.empty(len(mesh.loops), "i")
        mesh.loops.foreach_get("vertex_index", corner)
        h.update(np.round(at, 6).tobytes() + corner.tobytes())
        h.update(np.round(np.array(o.matrix_world), 6).tobytes())
        names = [g.name for g in o.vertex_groups]
        h.update(
            repr([[(names[g.group], round(g.weight, 4)) for g in v.groups] for v in mesh.vertices]).encode()
        )
        for paint in mesh.color_attributes:
            c = np.empty(len(paint.data) * 4, "f")
            paint.data.foreach_get("color", c)
            h.update(np.round(c, 4).tobytes())
        for m in mesh.materials:
            for n in m.node_tree.nodes if m and m.node_tree else ():
                if n.type == "TEX_IMAGE" and n.image:
                    h.update(f"{n.image.name}{tuple(n.image.size)}".encode())
        out[o.name] = h.hexdigest()[:16]
    with open(path, "w", encoding="utf8") as file:
        json.dump(out, file, ensure_ascii=False)
    print(f"@ {len(out)} 件按了手印")


def turned(rig, pose):
    """骨头绕世界的轴转。"""
    for name, angles in pose.items():
        b = rig.pose.bones.get(name)
        if b:
            rest = b.bone.matrix_local.to_3x3()
            way = Euler([math.radians(a) for a in angles]).to_matrix()
            b.rotation_mode = "QUATERNION"
            b.rotation_quaternion = (rest.inverted() @ way @ rest).to_quaternion()


def own_picture(material):
    """工作台渲染只认激活的那张图：挑顺着颜色接过来的里面最亮的一张，高光和法线图不算。"""
    tree = material.node_tree if material else None
    last = (
        next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if tree
        else None
    )
    look, found, done = [last] if last else [], [], set()
    while look:
        n = look.pop(0)
        if n in done:
            continue
        done.add(n)
        if n.type == "TEX_IMAGE" and n.image:
            found.append(n)
        for socket in n.inputs:
            if not any(k in socket.name for k in ("Normal", "Roughness", "Fac", "Vector", "Height")):
                look += [x.from_node for x in socket.links]
    if found:
        tree.nodes.active = max(found, key=lambda n: float(np.mean(np.array(n.image.pixels[:])[::97])))


def studio(size):
    """摆好机器，返回 (相机, 正中, 多高)。"""
    scene, mine = bpy.context.scene, seen()
    spots = np.array([o.matrix_world @ Vector(c) for o in mine for c in o.bound_box])
    low, high = spots.min(0), spots.max(0)
    middle, tall = Vector((low + high) / 2), float(np.max(high - low)) * 1.05
    lens = bpy.data.cameras.new("检查")
    camera = bpy.data.objects.new("检查", lens)
    scene.collection.objects.link(camera)
    scene.camera, lens.type, lens.ortho_scale = camera, "ORTHO", tall
    lens.clip_end = 20 * tall
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    for m in {m for o in mine for m in o.data.materials}:
        own_picture(m)
    look = scene.display.shading
    look.light, look.show_cavity = "STUDIO", True
    return camera, middle, tall


def photo(path, size):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    px = np.empty(size * size * 4, "f")
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)
    os.remove(path)
    return px.reshape(size, size, 4)


def pasted(shots, wide, path):
    shots = shots + [np.zeros_like(shots[0])] * (-len(shots) % wide)
    rows = [np.concatenate(shots[i : i + wide], 1) for i in range(0, len(shots), wide)]
    whole = np.concatenate(rows[::-1], 0)
    out = bpy.data.images.new("检查片", whole.shape[1], whole.shape[0])
    out.pixels.foreach_set(whole.ravel())
    out.filepath_raw, out.file_format = path, "PNG"
    out.save()


def ring(folder, lines, size=420, most=16):
    """每处毛病从外面凑近拍一张，圈在正中。动作里的毛病摆着那个动作拍。"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rig"))
    from check import BENDS

    camera, middle, tall = studio(size)
    scene, lens = bpy.context.scene, camera.data
    rig = next((o for o in scene.objects if o.type == "ARMATURE" and "pelvis" in o.data.bones), None)
    for b in rig.pose.bones if rig else ():
        for c in b.constraints:
            c.mute = True
    lens.ortho_scale = tall * 0.22
    y, x = np.mgrid[:size, :size] - size / 2
    edge = np.abs(np.hypot(x, y) - size * 0.16) < 3
    shots, told = [], []
    for line in lines:
        found = SPOT.search(line)
        if not found or len(shots) == most:
            continue
        at, pose = Vector(map(float, found.groups())), BENDS.get(line.split("：")[0], {})
        for b in rig.pose.bones if rig else ():
            b.matrix_basis.identity()
        if rig:
            turned(rig, pose)
        way = Vector((at.x - middle.x, at.y - middle.y, 0.02 * tall))
        way = way.normalized() if way.length > 0.03 * tall else Vector((0, -1, 0.1)).normalized()
        camera.location = at + way * 4 * tall
        camera.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
        px = photo(os.path.join(folder, "格.png"), size)
        px[edge] = 1, 0.05, 0.05, 1
        shots.append(px)
        told.append(line)
    pasted(shots, 4, os.path.join(folder, "毛病.png"))
    print("@ 毛病圈在", os.path.join(folder, "毛病.png"))
    for n, line in enumerate(told):
        print(f"@   第 {n // 4 + 1} 行第 {n % 4 + 1} 张：{line}")


def shoot(folder, size=360):
    """一格一格拍，再拼成一张 检查片.png。"""
    camera, middle, tall = studio(size)
    scene = bpy.context.scene
    look = scene.display.shading
    rig = next((o for o in scene.objects if o.type == "ARMATURE" and "pelvis" in o.data.bones), None)
    jobs = [("TEXTURE", a, None) for a in ROUND] + [("SINGLE", a, None) for a in ROUND]
    if rig:
        jobs += [("TEXTURE", a, p) for p in POSES for a in (20, 200)]
        for b in rig.pose.bones:
            for c in b.constraints:
                c.mute = True
        jobs += [(c, a, "近") for c in ("TEXTURE", "SINGLE") for a in (0, 45, 90)]
    shots = []
    wide = camera.data.ortho_scale
    for n, (colour, angle, pose) in enumerate(jobs):
        look.color_type = colour
        if rig:
            for b in rig.pose.bones:
                b.matrix_basis.identity()
            turned(rig, POSES.get(pose, {}))
        a = math.radians(angle)
        way = Vector((math.sin(a), -math.cos(a), 0.08))
        at = middle
        camera.data.ortho_scale = wide
        if pose == "近":  # the face, as large as it goes: on a whole figure its faults cannot be seen
            at = rig.matrix_world @ (rig.pose.bones["head"].head * 0.6 + rig.pose.bones["head"].tail * 0.4)
            camera.data.ortho_scale = 0.3 * tall
        camera.location = at + way * 4 * tall
        camera.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
        shots.append(photo(os.path.join(folder, f"格{n:02}.png"), size))
    path = os.path.join(folder, "检查片.png")
    pasted(shots, len(ROUND), path)
    print("@ 检查片", path)


if __name__ == "__main__":
    what, model, to = sys.argv[1:4]
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(model), load_ui=False)
    if what == "prints":
        prints(os.path.abspath(to))
    elif what == "ring":
        with open(to, encoding="utf8") as file:
            ring(os.path.dirname(os.path.abspath(to)), json.load(file))
    else:
        os.makedirs(to, exist_ok=True)
        shoot(os.path.abspath(to), *map(int, sys.argv[4:5]))
