# SPDX-License-Identifier: GPL-3.0-only
"""Convert an evaluated character to Blender data, without changing the source rig."""

from pathlib import Path

import bpy

from .backend import Model
from .retarget import keyed
from .rig import activate, map_body


def camera_copy(source, collection):
    if not source:
        return None
    camera = bpy.data.objects.new("Camera • Native", bpy.data.cameras.new("Camera • Native"))
    collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    for name in (
        "sensor_width",
        "sensor_height",
        "sensor_fit",
        "clip_start",
        "clip_end",
        "shift_x",
        "shift_y",
    ):
        setattr(camera.data, name, getattr(source.data, name))
    return camera


def sample_camera(src, cam, frame):
    ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
    cam.matrix_world = ev.matrix_world
    for key in ("location", "rotation_quaternion"):
        cam.keyframe_insert(key, frame=frame)
    for name in ("type", "lens", "ortho_scale"):
        setattr(cam.data, name, getattr(ev.data, name))
        cam.data.keyframe_insert(name, frame=frame)


def new_skeleton(src, collection):
    arm = bpy.data.objects.new("Armature • Native", bpy.data.armatures.new("Deform"))
    collection.objects.link(arm)
    activate(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = arm.data.edit_bones
    try:
        for b in src.data.bones:
            dst = bones.new(b.name)
            dst.head = b.head_local
            dst.tail = b.tail_local
            dst.matrix = b.matrix_local
            dst.use_deform = b.use_deform
        for b in src.data.bones:
            if b.parent:
                bones[b.name].parent = bones[b.parent.name]
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    arm.rotation_mode = "QUATERNION"
    arm.show_in_front = True
    return arm


def sample_arm(src, arm, frame, prev):
    ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
    arm.matrix_world = ev.matrix_world
    for key in ("location", "rotation_quaternion", "scale"):
        arm.keyframe_insert(key, frame=frame)
    for pb in arm.pose.bones:
        source = ev.pose.bones[pb.name]
        parent = source.parent
        kw = dict(parent_matrix=parent.matrix, parent_matrix_local=parent.bone.matrix_local) if parent else {}
        pb.matrix_basis = pb.bone.convert_local_to_pose(
            source.matrix, pb.bone.matrix_local, invert=True, **kw
        )
        keyed(pb, frame, prev, True, True)


def copy_materials(mesh, images, materials):
    for i, src in enumerate(list(mesh.materials)):
        if not src:
            continue
        if src not in materials:
            mat = src.copy()
            mat.name = src.name + " • Native"
            mat.animation_data_clear()
            if "mr_original" in mat:
                del mat["mr_original"]
            if mat.node_tree:
                mat.node_tree.animation_data_clear()
                for node in mat.node_tree.nodes:
                    image = getattr(node, "image", None)
                    if not image or image.packed_file or image.source != "FILE":
                        continue
                    if image not in images:
                        path = Path(bpy.path.abspath(image.filepath))
                        if not path.is_file():
                            continue
                        packed = image.copy()
                        packed.pack()
                        images[image] = packed
                    node.image = images[image]
            materials[src] = mat
        mesh.materials[i] = materials[src]


def clone_mesh(src, arm, collection, cache):
    if cache:
        dg = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(src.evaluated_get(dg), depsgraph=dg)
    else:
        mesh = src.data.copy()
        if mesh.shape_keys:
            mesh.shape_keys.animation_data_clear()
    obj = bpy.data.objects.new(src.name + " • Native", mesh)
    collection.objects.link(obj)
    obj.matrix_world = src.matrix_world
    if arm:
        obj.parent = arm
        obj.matrix_parent_inverse = arm.matrix_world.inverted_safe()
        if not obj.vertex_groups:
            for group in src.vertex_groups:
                obj.vertex_groups.new(name=group.name)
        for mod in src.modifiers:
            if mod.type != "ARMATURE":
                continue
            skin = obj.modifiers.new("Skin", "ARMATURE")
            skin.object = arm
            skin.use_deform_preserve_volume = mod.use_deform_preserve_volume
            skin.vertex_group = mod.vertex_group
            skin.invert_vertex_group = mod.invert_vertex_group
            skin.use_multi_modifier = mod.use_multi_modifier
    else:
        obj.shape_key_add(name="Basis", from_mix=False)
    return obj


def sample_mesh(src, obj, frame, cache):
    ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if cache:
        if len(ev.data.vertices) != len(obj.data.vertices):
            raise ValueError("网格拓扑改变，无法逐帧烘焙")
        key = obj.shape_key_add(name="Frame " + str(frame), from_mix=False)
        from array import array

        coords = array("f", [0]) * (len(ev.data.vertices) * 3)
        ev.data.vertices.foreach_get("co", coords)
        key.data.foreach_set("co", coords)
        for offset in (-1, 0, 1):
            key.value = float(offset == 0)
            key.keyframe_insert("value", frame=frame + offset)
        obj.matrix_world = ev.matrix_world
        obj.rotation_mode = "QUATERNION"
        for key in ("location", "rotation_quaternion", "scale"):
            obj.keyframe_insert(key, frame=frame)
    elif obj.data.shape_keys:
        for block in obj.data.shape_keys.key_blocks[1:]:
            block.value = ev.data.shape_keys.key_blocks[block.name].value
            block.keyframe_insert("value", frame=frame)


def bake(context, root, cache=False, directory=None, first=None, last=None, rename=False):
    scene = context.scene
    original = context.active_object
    initial = scene.frame_current, scene.frame_subframe
    start = scene.frame_start if first is None else first
    end = scene.frame_end if last is None else last
    model = Model(root)
    meshes = list(model.meshes())
    if not meshes or end < start:
        raise ValueError("请检查模型及烘焙帧范围")
    if cache and sum(len(m.data.vertices) for m in meshes) * (end - start + 1) * 12 > 1024**3:
        raise ValueError("形态键数据预计超过 1 GiB，请缩短烘焙区间或使用骨骼输出")
    before = {
        x
        for group in (
            bpy.data.meshes,
            bpy.data.armatures,
            bpy.data.actions,
            bpy.data.materials,
            bpy.data.images,
            bpy.data.cameras,
        )
        for x in group
    }
    coll = bpy.data.collections.new("Native • " + root.name)
    scene.collection.children.link(coll)
    out = None
    try:
        scene.frame_set(start)
        source = model.armature()
        arm = None if cache else new_skeleton(source, coll)
        if arm:
            arm.matrix_world = source.matrix_world
        pairs = [(src, clone_mesh(src, arm, coll, cache)) for src in meshes]
        images, materials = {}, {}
        for _, obj in pairs:
            copy_materials(obj.data, images, materials)
        cam = camera_copy(scene.camera, coll) if directory else None
        prev = {}
        for f in range(start, end + 1):
            scene.frame_set(f)
            if arm:
                sample_arm(source, arm, f, prev)
            for src, obj in pairs:
                sample_mesh(src, obj, f, cache)
            if cam:
                sample_camera(scene.camera, cam, f)
        if rename and arm:
            for name, bone in map_body(source).items():
                arm.data.bones[bone.name].name = "DEF-" + name
        if directory:
            out = bpy.data.scenes.new("MRelay Native")
            out.collection.children.link(coll)
            out.frame_start = start
            out.frame_end = end
            out.frame_current = start
            out.camera = cam
            for prop in (
                "fps",
                "fps_base",
                "resolution_x",
                "resolution_y",
                "resolution_percentage",
                "engine",
            ):
                setattr(out.render, prop, getattr(scene.render, prop))
            folder = Path(bpy.path.abspath(directory)).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            stem = bpy.path.clean_name(root.name) + (" - Geometry" if cache else " - Native")
            path = folder / (stem + ".blend")
            index = 1
            while path.exists():
                path = folder / (stem + "-" + str(index) + ".blend")
                index += 1
            # A libraries.write file alone has no startup workspace. Append only
            # this scene in an isolated, script-disabled Blender, never the user's.
            import tempfile

            from ..core import procenv

            with tempfile.TemporaryDirectory(dir=folder, prefix=".mrelay-") as tmp:
                source = str(Path(tmp) / "source.blend")
                output = Path(tmp) / "result.blend"
                bpy.data.libraries.write(source, {out}, path_remap="ABSOLUTE")
                cmd = [
                    bpy.app.binary_path,
                    "--background",
                    "--offline-mode",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "8",
                    "--python",
                    str(Path(__file__).with_name("pack_scene.py")),
                    "--",
                    source,
                    str(output),
                ]
                policy = procenv.Policy(programs=frozenset({Path(bpy.app.binary_path)}))
                result = procenv.spawn(policy, cmd, feature="mmd.pack")
                stdout, _ = result.communicate()
                if result.returncode or not output.exists():
                    raise RuntimeError(stdout.decode("utf8", "replace")[-500:])
                if path.exists():
                    raise FileExistsError(path)
                output.rename(path)
            return path
        return coll
    except Exception:
        if not directory:
            for obj in list(coll.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(coll)
        raise
    finally:
        if out:
            bpy.data.scenes.remove(out)
        if directory:
            for obj in list(coll.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(coll)
        if directory:
            for group in (
                bpy.data.meshes,
                bpy.data.armatures,
                bpy.data.cameras,
                bpy.data.materials,
                bpy.data.images,
                bpy.data.actions,
            ):
                for item in list(group):
                    if item not in before and item.users == 0:
                        group.remove(item)
        scene.frame_set(initial[0], subframe=initial[1])
        if original:
            activate(original)
