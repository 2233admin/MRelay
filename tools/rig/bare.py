# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""脱了衣服看身体对不对：比例和真人的范围比，手和八具标准素体比，再出一张光身子的图。

python bare.py 成品.blend 素体 [图.png]      有一样不对就报错退出，说清差多少、往哪边改

衣服盖住的地方也要过：手从袖口伸出来、一绑骨头，下面的错就全露出来。"""

import json
import math
import os
import sys

import bpy
import home
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# isort: split
from mrelay.asset import joints, palm
from mrelay.character import anatomy

SAID = {
    "elbow / upper arm": "肘比上臂", "forearm / elbow": "小臂比肘", "wrist / forearm": "手腕比小臂",
    "wrist wide / deep": "手腕的宽比厚", "wrist / length of forearm": "手腕粗比小臂长",
    "elbow / length of forearm": "肘粗比小臂长", "forearm / upper arm, length": "小臂长比上臂长",
    "hand / forearm, length": "手长比小臂长", "palm / hand, width to length": "手掌宽比手长",
    "knee / thigh": "膝比大腿", "calf / knee": "小腿肚比膝", "ankle / calf": "脚踝比小腿肚",
    "knee / length of shin": "膝粗比小腿长", "ankle / length of shin": "脚踝粗比小腿长",
    "shin / thigh, length": "小腿长比大腿长", "foot / shin, length": "脚长比小腿长",
    "arm hangs to": "手臂垂到哪里", "wrist / ankle": "手腕比脚踝",
}  # fmt: skip
FULL = 0.72  # thinner than this inside the closest cloth looks like a stick in a tube
PARTS = {
    "腰": ("spine_02", "spine_03"), "胸": ("spine_03", "neck_01"), "脖子": ("neck_01", "head"),
    "上臂": ("upperarm_l", "lowerarm_l"), "前臂": ("lowerarm_l", "hand_l"), "小腿": ("calf_l", "foot_l"),
}  # fmt: skip
SAME = {
    "shoulder": "upperarm_l", "elbow": "lowerarm_l", "wrist": "hand_l", "tip": "middle_tip_l",
    "knee": "calf_l", "ankle": "foot_l",
}  # fmt: skip
VIEWS = 0, 40, 90, 180
with open(os.path.join(home.SRC, "character", "assets", "anatomy.json"), encoding="utf8") as file:
    RANGES = json.load(file)["ranges"]


def skin(o):
    mesh = o.data
    mesh.calc_loop_triangles()
    p = np.array([o.matrix_world @ v.co for v in mesh.vertices])
    return anatomy.welded(p, np.array([t.vertices for t in mesh.loop_triangles]))


def check(p, f, known=None):
    """[一句话]，空的就是过了。`known` 是已经知道的关节，没有就从皮肤上量。"""
    said = []
    ratios = palm.read(p, f)
    for name, (value, low, high) in palm.odd(ratios).items():
        side = "小" if value < low else "大"
        said.append(f"手：{name} 是 {value:.2f}，该在 {low:.2f} 到 {high:.2f}，偏{side}")
    q = p - [(p[:, 0].max() + p[:, 0].min()) / 2, 0, p[:, 2].min()]
    q, g, _ = anatomy.headed(q, f)
    q, at, _ = anatomy.standing(q, g)
    if known:
        drop = np.array([(p[:, 0].max() + p[:, 0].min()) / 2, 0, p[:, 2].min()])
        at |= {mine: np.array(known[theirs]) - drop for mine, theirs in SAME.items()}
    people, _, _ = anatomy.build(q, g, at)
    for name, (value, low, high) in anatomy.odd(people, RANGES).items():
        near = low if value < low else high
        said.append(
            f"身体：{SAID.get(name, name)} 是 {value:.2f}，真人 {low:.2f} 到 {high:.2f}，"
            f"前一样要乘 {near / value:.2f}"
        )
    return said


def picture(o, p, f, path):
    """四面全身加两张手，没有衣服、没有颜色。"""
    scene = bpy.context.scene
    for other in scene.objects:
        other.hide_render = other != o
    data = bpy.data.cameras.new("看")
    eye = bpy.data.objects.new("看", data)
    scene.collection.objects.link(eye)
    scene.camera, data.type = eye, "ORTHO"
    scene.render.engine = "BLENDER_WORKBENCH"
    shade = scene.display.shading
    shade.light, shade.color_type, shade.single_color = "STUDIO", "SINGLE", (0.8, 0.72, 0.68)
    shade.show_cavity = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = scene.render.resolution_y = 600
    at = joints.measure(p, f)
    low, high = p.min(0), p.max(0)
    hand, tip = np.array(at["hand_l"]), np.array(at["middle_tip_l"])
    size = float((high - low).max())
    shots = [((low + high) / 2, turn, size * 1.05) for turn in VIEWS]
    near = float(np.linalg.norm(tip - hand)) * 2.2
    shots += [((hand + tip) / 2, 0, near), ((hand + tip) / 2, 90, near)]
    tiles = []
    for i, (middle, turn, wide) in enumerate(shots):
        a = math.radians(turn)
        way = Vector((math.sin(a), -math.cos(a), 0.05))
        eye.location = Vector(middle) + way * 5 * size
        eye.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
        data.ortho_scale, data.clip_end = wide, 20 * size
        scene.render.filepath = f"{os.path.splitext(path)[0]}_{i}.png"
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        px = np.empty(600 * 600 * 4, "f")
        image.pixels.foreach_get(px)
        tiles.append(px.reshape(600, 600, 4))
        bpy.data.images.remove(image)
        os.remove(scene.render.filepath)
    sheet = np.concatenate([np.concatenate(tiles[3:], 1), np.concatenate(tiles[:3], 1)], 0)
    out = bpy.data.images.new("一张", 1800, 1200)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw, out.file_format = path, "PNG"
    out.save()


def round_of(tree, at, way, far):
    """从骨头往四周看到的那一圈有多大（中位数）；一半以上看不见就是 None。"""
    x = np.cross(way, [0, 1, 0] if abs(way[1]) < 0.9 else [1, 0, 0])
    x = x / np.linalg.norm(x)
    y = np.cross(way, x)
    seen = []
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        hit = tree.ray_cast(Vector(at), Vector(x * np.cos(a) + y * np.sin(a)), far)
        seen.append(hit[3] if hit[0] is not None else np.nan)
    return None if np.isnan(seen).mean() > 0.5 else float(np.nanmedian(seen))


def filled(p, f, known, cloth):
    """每一段身体占了最贴身那圈衣服的几成：比例都像人，放进这套衣服里也可能太瘦或太胖。"""
    body = BVHTree.FromPolygons(np.asarray(p).tolist(), np.asarray(f).tolist())
    worn = [BVHTree.FromPolygons(*(np.asarray(x).tolist() for x in skin(o))) for o in cloth]
    out = {}
    for name, (a, b) in PARTS.items():
        a, b = np.array(known[a]), np.array(known[b])
        long = np.linalg.norm(b - a)
        way = (b - a) / long
        full = []
        for t in (0.1, 0.35, 0.6, 0.85):
            spot, far = a + (b - a) * t, 1.5 * long + 0.05
            mine = round_of(body, spot, way, far)
            near = [r for tree in worn if mine and (r := round_of(tree, spot, way, far)) and r > 0.6 * mine]
            if near:
                full.append(mine / min(near))
        if full:
            out[name] = max(full)
    return out


def main(path, name="素体", image=None):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    o = bpy.data.objects[name]
    p, f = skin(o)
    known = json.loads(o["关节"])["现在" if "站直" in o.data.attributes else "标准"] if "关节" in o else None
    said = check(p, f, known)
    if known:
        cloth = [x for x in bpy.context.scene.objects if x.type == "MESH" and x != o and not x.hide_render]
        full = filled(p, f, known, cloth)
        print("@ 身体占贴身衣服的几成：", "，".join(f"{k} {v:.0%}" for k, v in full.items()))
        for k, v in full.items():
            if v < FULL:
                said.append(f"{k}：只占贴身那圈衣服的 {v:.0%}，太瘦，这一段粗细要乘 {0.9 / v:.2f}")
    for line in said:
        print("@", line)
    print("@ 身体和手都在人的范围里" if not said else f"@ {len(said)} 处不像人")
    if image:
        picture(o, p, f, os.path.abspath(image))
        print("@ 图：", image, "一定要看：比例过了也可能有坑、有折")
    return len(said)


if __name__ == "__main__":
    sys.exit(bool(main(*sys.argv[1:4])))
