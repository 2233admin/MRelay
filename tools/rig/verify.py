# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把导出的文件重新读进一个空场景，核对，再摆姿势拍下来：python verify.py 文件夹 [图名]

核对：骨头、件数、面数、高度、贴图、每个点都有骨头带；FBX 和 GLB 弯同一根骨头，动的距离要一样。"""

import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

POSES = [
    {},
    {"upperarm_l": (0, -45, 0), "upperarm_r": (0, 30, 0), "head": (0, 6, 15)},
    {"thigh_l": (-28, 0, 0), "calf_l": (20, 0, 0), "thigh_r": (20, 0, 0)},
]
LOOKS = [{}, {"eyeBlinkL": 1, "eyeBlinkR": 1}, {"eyeBlinkL": 0.5, "eyeBlinkR": 0.5}, {"jawOpen": 1}]


def put(rig, turns):
    for b in rig.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    world = rig.matrix_world
    for name, turn in turns.items():
        pose = rig.pose.bones[name]
        at = Matrix.Translation(world @ pose.head)
        spin = Euler([np.radians(v) for v in turn]).to_matrix().to_4x4()
        pose.matrix = world.inverted() @ at @ spin @ at.inverted() @ world @ pose.matrix
        bpy.context.view_layer.update()


def spots(meshes):
    graph, out = bpy.context.evaluated_depsgraph_get(), {}
    for o in meshes:
        m = o.evaluated_get(graph).to_mesh()
        out[o.name.split(".")[0]] = np.array([o.matrix_world @ v.co for v in m.vertices])
    return out


def read(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    (bpy.ops.import_scene.gltf if path.endswith("glb") else bpy.ops.import_scene.fbx)(filepath=path)
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == rig]
    wrong = []
    for o in meshes:
        bare = sum(not any(g.weight > 0 for g in v.groups) for v in o.data.vertices)
        if bare:
            wrong.append(f"{o.name} 有 {bare} 个点没有骨头带")
        if not any(n.type == "TEX_IMAGE" and n.image for m in o.data.materials for n in m.node_tree.nodes):
            wrong.append(f"{o.name} 没有贴图")
        on = (
            [k.name for k in o.data.shape_keys.key_blocks[1:] if abs(k.value) > 1e-3]
            if o.data.shape_keys
            else []
        )
        if on:
            wrong.append(f"{o.name} 一导进去就带着表情：{'、'.join(on)}")
    still = spots(meshes)
    everything = np.concatenate(list(still.values()))
    told = {
        "bones": sorted(b.name for b in rig.data.bones if b.name != "Armature"),
        "meshes": sorted(still),
        "triangles": sum(len(f.vertices) - 2 for o in meshes for f in o.data.polygons),
        "keys": sorted({k.name for o in meshes if o.data.shape_keys for k in o.data.shape_keys.key_blocks}),
        "size": np.ptp(everything, axis=0).round(3).tolist(),
    }
    put(rig, POSES[1])
    told["moved"] = round(float(max(np.linalg.norm(v, axis=1).max() for v in spots(meshes).values())), 3)
    return rig, told, wrong


def shoot(rig, name):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light, shading.color_type = "FLAT", "TEXTURE"
    shading.show_shadows, shading.show_cavity = False, True
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = 560, 760
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", 1.25
    scene.collection.objects.link(cam)
    scene.camera = cam
    rows = []
    for turns in POSES:
        put(rig, turns)
        for turn in (0, 71, 180):
            a = np.radians(turn)
            cam.location = Vector((4 * np.sin(a), -4 * np.cos(a), 0.55))
            cam.rotation_euler = (np.pi / 2, 0, a)
            scene.render.filepath = f"{name}_{len(rows)}.png"
            bpy.ops.render.render(write_still=True)
            rows.append(scene.render.filepath)
    put(rig, {})
    head = rig.matrix_world @ rig.pose.bones["head"].head
    cam.data.ortho_scale = 0.36
    scene.render.resolution_y = 420
    for n, look in enumerate(LOOKS):
        for o in bpy.data.objects:
            if o.type == "MESH" and o.data.shape_keys:
                for key in o.data.shape_keys.key_blocks[1:]:
                    key.value = look.get(key.name, 0)
        for turn in (0, 71):
            a = np.radians(turn)
            cam.location = Vector((4 * np.sin(a), -4 * np.cos(a), head.z + 0.11))
            cam.rotation_euler = (np.pi / 2, 0, a)
            scene.render.filepath = f"{name}_脸{n}_{turn}.png"
            bpy.ops.render.render(write_still=True)
    return rows


def main(folder, name=None):
    seen, bad = {}, []
    for kind in ("fbx", "glb"):
        rig, seen[kind], wrong = read(os.path.join(os.path.abspath(folder), "Character_LOD0." + kind))
        bad += [f"{kind}：{line}" for line in wrong]
        print("@", kind, {k: len(v) if k == "bones" else v for k, v in seen[kind].items()}, flush=True)
    for k in ("bones", "meshes", "triangles", "keys"):
        if seen["fbx"][k] != seen["glb"][k]:
            bad.append(f"FBX 和 GLB 的 {k} 不一样")
    for k in ("size", "moved"):
        if not np.allclose(seen["fbx"][k], seen["glb"][k], atol=0.005):
            bad.append(f"FBX 和 GLB 的 {k} 不一样：{seen['fbx'][k]}，{seen['glb'][k]}")
    if name:
        shoot(rig, os.path.abspath(name))
    for line in bad:
        print("@ " + line)
    print("@ 读回来没问题" if not bad else f"@ {len(bad)} 处不对")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
