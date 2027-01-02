# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把绑好的角色整理成游戏能用的样子，导出 FBX 和 GLB。用法见 README.md。

细分收到底模（点落在细分后的面上），布不再做双层，衣服盖住的皮肤删掉；所有颜色烘进一张图，
几百个小件并成几件，名字改成英文；另外出两级更省的。控制器不导出，只留在 Blender 里。"""

import json
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import face as look_at


def parts_of():
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]


def only(o):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


def settled(o, finer):
    """细分改成点落在光滑面上的底模；`finer` 的件多留一级。去掉布的厚度，骨架留着。"""
    smooth = [m for m in o.modifiers if m.type == "SUBSURF"]
    others = {m.name for m in o.modifiers if m.type not in {"SUBSURF", "SOLIDIFY", "ARMATURE"}}
    for m in o.modifiers:
        m.show_viewport = m.type == "SUBSURF" or m.name in others
        if m.type == "SUBSURF":
            m.levels = 1
    graph = bpy.context.evaluated_depsgraph_get()
    done = o.evaluated_get(graph)
    if (smooth and finer) or others:
        o.data = bpy.data.meshes.new_from_object(done, preserve_all_data_layers=True, depsgraph=graph)
        assert o.data.polygons, o.name
    elif smooth:
        fine, many = done.to_mesh(), len(o.data.vertices)
        p = np.empty(len(fine.vertices) * 3, "f")
        fine.vertices.foreach_get("co", p)
        done.to_mesh_clear()
        o.data.vertices.foreach_set("co", p[: many * 3])
    for m in [m for m in o.modifiers if m.type != "ARMATURE"]:
        o.modifiers.remove(m)
    for m in o.modifiers:
        m.show_viewport = True
    o.data.shade_smooth()


def tree(objects):
    points, faces = [], []
    for o in objects:
        at, n = o.matrix_world, len(points)
        points += [at @ v.co for v in o.data.vertices]
        faces += [[n + i for i in f.vertices] for f in o.data.polygons]
    return BVHTree.FromPolygons(points, faces) if faces else None


def cull(body, cloth, hair, tall):
    """删掉从哪边都看不见的皮肤。朝外半圈的每个方向都很快碰到衣服才算，边上留一圈。"""
    covers = [(t, far * tall) for t, far in ((tree(cloth), 0.12), (tree(hair), 0.06)) if t]
    spots = [(0.0, 0.0)] + [(a, r) for r in (0.5, 1.0) for a in np.arange(6) * np.pi / 3 + r]
    mesh, at = body.data, body.matrix_world
    hidden = np.zeros(len(mesh.polygons), bool)
    for n, face in enumerate(mesh.polygons):
        way = face.normal
        side = way.orthogonal().normalized()
        up = way.cross(side)
        start = at @ face.center + way * 0.0005 * tall
        for a, r in spots:
            ray = way * np.cos(r) + (side * np.cos(a) + up * np.sin(a)) * np.sin(r)
            if all(t.ray_cast(start, ray, far)[0] is None for t, far in covers):
                break
        else:
            hidden[n] = True
    corners = [list(f.vertices) for f in mesh.polygons]
    for _ in range(1):
        kept = {v for n, c in enumerate(corners) if not hidden[n] for v in c}
        hidden &= ~np.array([any(v in kept for v in c) for c in corners])
    only(body)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh.polygons.foreach_set("select", hidden)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.mesh.delete(type="FACE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return int(hidden.sum())


def picture(o):
    """这一件自己的底色图有多大，没有就是 None。"""
    sizes = [
        tuple(node.image.size)
        for m in o.data.materials
        if m and m.node_tree
        for node in m.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image and node.image.name.endswith("织色")
    ]
    return sizes[0] if sizes else None


def unfold(parts, body, wide):
    """给每一件在大图上分一块地方，写进 UV 层 atlas。"""
    want = {}
    for o in parts:
        size = picture(o)
        if size and "织色" in o.data.uv_layers:
            layer = o.data.uv_layers["织色"]
            uv = np.empty(len(layer.data) * 2, "f")
            layer.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
            low, high = uv.min(0), uv.max(0)
            span = np.maximum(high - low, 1e-5)
            want[o] = (uv - low) / span, span * size
        else:
            o.data.uv_layers.active = o.data.uv_layers.new(name="atlas")
            painted = o.data.color_attributes.get("Apricot") is not None
            if painted:
                only(o)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.004)
                bpy.ops.object.mode_set(mode="OBJECT")
            uv = np.empty(len(o.data.loops) * 2, "f")
            o.data.uv_layers["atlas"].data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
            if painted:
                size = np.array([2048, 2048] if o == body else [320, 320])
            else:  # one flat colour a material: a small square, every material its own strip
                slot = np.repeat(
                    [f.material_index for f in o.data.polygons], [len(f.vertices) for f in o.data.polygons]
                )
                many = max(len(o.data.materials), 1)
                uv = np.stack([(slot + 0.5) / many, np.full(len(slot), 0.5)], 1)
                size = np.array([16 * many, 16])
            want[o] = uv, np.asarray(size, float)
    gap = 6

    def laid(scale):
        """一排一排摆，高的在前。摆不下返回 None。"""
        x, y, row, out = gap, gap, 0, {}
        for o, (_, size) in sorted(want.items(), key=lambda t: -t[1][1][1]):
            w, h = np.maximum(np.ceil(size * (scale if max(size) > 64 else 1)), 8)
            if x + w + gap > wide:
                x, y, row = gap, y + row + gap, 0
            if x + w + gap > wide or y + h + gap > wide:
                return None
            out[o] = x, y, w, h
            x, row = x + w + gap, max(row, h)
        return out

    scale = next(s for s in np.arange(1.0, 0.05, -0.02) if laid(s))
    for o, (x, y, w, h) in laid(scale).items():
        uv = (want[o][0] * (w - 2, h - 2) + (x + 1, y + 1)) / wide
        layer = o.data.uv_layers.get("atlas") or o.data.uv_layers.new(name="atlas")
        layer.data.foreach_set("uv", uv.astype("f").ravel())
        o.data.uv_layers.active = layer
        layer.active_render = True
    return scale


def bake(o, wide, path):
    """每种材质的底色直接发光，烘进一张图。"""
    image = bpy.data.images.new("T_Character", wide, wide)
    image.filepath_raw, image.file_format = path, "PNG"
    for m in {m for m in o.data.materials if m}:
        t = m.node_tree
        out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
        last = out.inputs["Surface"].links[0].from_node
        if last.type != "EMISSION":
            glow = t.nodes.new("ShaderNodeEmission")
            source = last.inputs["Base Color"]
            if source.links:
                t.links.new(source.links[0].from_socket, glow.inputs["Color"])
            else:
                glow.inputs["Color"].default_value = source.default_value
            t.links.new(glow.outputs[0], out.inputs["Surface"])
        else:
            last.inputs["Strength"].default_value = 1
        node = t.nodes.new("ShaderNodeTexImage")
        node.image = image
        t.nodes.active = node
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.samples, scene.cycles.device = "CYCLES", 1, "CPU"
    scene.render.threads_mode, scene.render.threads = "FIXED", 8
    only(o)
    bpy.ops.object.bake(type="EMIT", margin=6, use_clear=True)
    image.save()
    return image


def material(name, image):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    shade = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    node = t.nodes.new("ShaderNodeTexImage")
    node.image = image
    t.links.new(node.outputs["Color"], shade.inputs["Base Color"])
    shade.inputs["Roughness"].default_value = 0.9
    shade.inputs["Specular IOR Level"].default_value = 0.1
    return m


def triangles(objects):
    return sum(len(f.vertices) - 2 for o in objects for f in o.data.polygons)


def export(folder, name, rig, meshes):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    for o in (rig, *meshes):
        o.select_set(True)
    bpy.context.view_layer.objects.active = rig
    base = os.path.join(folder, name)
    bpy.ops.export_scene.gltf(
        filepath=base + ".glb", export_format="GLB", use_selection=True, export_animations=False,
        export_influence_nb=4, export_def_bones=False, export_morph=True,
    )  # fmt: skip
    bpy.ops.export_scene.fbx(
        filepath=base + ".fbx", use_selection=True, object_types={"ARMATURE", "MESH"}, add_leaf_bones=False,
        bake_anim=False, use_armature_deform_only=False, mesh_smooth_type="FACE", path_mode="COPY",
        embed_textures=True, armature_nodetype="NULL",
    )  # fmt: skip
    return {k: round(os.path.getsize(f"{base}.{k}") / 1e6, 1) for k in ("glb", "fbx")}


def main(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["out"]), load_ui=False)
    game, wide = plan["game"], plan["game"].get("texture", 4096)
    folder = os.path.abspath(game["folder"])
    os.makedirs(folder, exist_ok=True)
    rig = bpy.data.objects["骨架"]
    for bone in rig.pose.bones:
        for tie in list(bone.constraints):
            bone.constraints.remove(tie)
    parts = parts_of()
    for o in parts:
        settled(o, any(k in o.name for k in game.get("finer", ())))
    body = bpy.data.objects[plan["body"]]
    tall = body.dimensions.z
    kind = {}
    for o in parts:
        kind[o] = next(
            (k for k, words in game["meshes"].items() if any(w in o.name for w in words)), game["rest"]
        )
    cloth = [o for o in parts if kind[o] not in {"Body", "Face", "Hair"}]
    at = {b.name: np.array(rig.matrix_world @ b.head_local) for b in rig.data.bones}
    look = game["face"]
    for o in parts:
        look_at.mark(
            o,
            next((role for role, words in look["roles"].items() if any(w in o.name for w in words)), "skin"),
        )
    q = look_at.points(body)
    near = q[
        (np.abs(q[:, 2] - (at["neck_01"][2] + at["head"][2]) / 2) < 0.01 * tall)
        & (np.abs(q[:, 0]) < 0.06 * tall)
    ]
    eyes = [o for o in parts if any(w in o.name for w in look["roles"]["Eye"])]
    marks = look_at.rings(body, eyes, look["mouth"], at["head"], near)
    gone = cull(body, cloth, [o for o in parts if kind[o] == "Hair"], tall)
    print(f"@ 收到底模 {triangles(parts)} 三角，删掉看不见的皮肤 {gone} 面", flush=True)
    scale = unfold(parts, body, wide)
    copies = []
    for o in parts:
        c = o.copy()
        c.data = o.data.copy()
        c.modifiers.clear()
        bpy.context.scene.collection.objects.link(c)
        copies.append(c)
    for other in bpy.context.selected_objects:
        other.select_set(False)
    for c in copies:
        c.select_set(True)
    bpy.context.view_layer.objects.active = whole = copies[0]
    bpy.ops.object.join()
    image = bake(whole, wide, os.path.join(folder, "T_Character.png"))
    bpy.data.objects.remove(whole)
    print(f"@ 一张 {wide} 的图，原图按 {scale:.2f} 放进去", flush=True)

    meshes = []
    for name, mine in {k: [o for o in parts if kind[o] == k] for k in dict.fromkeys(kind.values())}.items():
        made = material(f"M_{name}", image)
        for o in mine:
            for layer in [x for x in o.data.uv_layers if x.name != "atlas"]:
                o.data.uv_layers.remove(layer)
            for paint in list(o.data.color_attributes):
                o.data.color_attributes.remove(paint)
            o.data.materials.clear()
            o.data.materials.append(made)
            o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons))
            o.vertex_groups.active_index = 0
        for other in bpy.context.selected_objects:
            other.select_set(False)
        for o in mine:
            o.select_set(True)
        first = max(mine, key=lambda o: len(o.data.vertices))
        bpy.context.view_layer.objects.active = first
        if len(mine) > 1:
            bpy.ops.object.join()
        most = game.get("most", {}).get(name)
        if most and triangles([first]) > most:
            first.modifiers.new("省面", "DECIMATE").ratio = most / triangles([first])
            only(first)
            bpy.ops.object.modifier_move_to_index(modifier="省面", index=0)
            bpy.ops.object.modifier_apply(modifier="省面")
        first.name = first.data.name = f"SK_{name}"
        meshes.append(first)
    keep = {rig, *meshes}
    for o in [o for o in bpy.data.objects if o not in keep]:
        bpy.data.objects.remove(o)
    rig.name = rig.data.name = "Armature"  # Unreal then adds no bone above the root
    faces = [o for o in meshes if o.name in {"SK_Body", "SK_Face"}]
    print("@ 表情", {o.name: look_at.add(o, marks) for o in faces})
    sizes = {"LOD0": (triangles(meshes), export(folder, "Character_LOD0", rig, meshes))}
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "Character.blend"), compress=True)
    for n, share in enumerate(game.get("lods", (0.5, 0.25)), 1):
        for o in faces:
            o.shape_key_clear()
        for o in meshes:
            m = o.modifiers.new("省面", "DECIMATE")
            m.ratio = share if n == 1 else share / game.get("lods", (0.5, 0.25))[n - 2]
            only(o)
            bpy.ops.object.modifier_move_to_index(modifier=m.name, index=0)
            bpy.ops.object.modifier_apply(modifier=m.name)
        for o in faces:
            look_at.add(o, marks)
        sizes[f"LOD{n}"] = triangles(meshes), export(folder, f"Character_LOD{n}", rig, meshes)
    for name, (many, size) in sizes.items():
        print(f"@ {name}：{many} 三角，{size}", flush=True)
    print(f"@ 骨头 {len(rig.data.bones)} 根，{len(meshes)} 件，1 张图")


if __name__ == "__main__":
    main(sys.argv[1])
