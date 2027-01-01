# SPDX-License-Identifier: GPL-3.0-only
"""The only part that needs Blender. Run by Blender's Python:

    blend.py read IN.blend OUT.npz [OBJECT]   meshes as they are seen and as they are wired; triangles of a game file joined
    blend.py all OUT_FOLDER IN.blend ...      the same of many files, 0.npz, 1.npz, ...; one that cannot be read is left out
    blend.py voxel IN.npz OUT.npz SIZE        a copy remeshed in cubes of SIZE metres, for proof.py
    blend.py write IN.npz OUT.blend           one object "Head" out of `points`, `faces`"""

import math
import sys
from pathlib import Path

import bpy  # before bmesh, which comes with it
import numpy as np

import bmesh  # isort: skip

SMOOTH = {"SUBSURF", "MULTIRES"}


def packed(faces):
    return {"corners": np.array([v for f in faces for v in f], int), "sizes": np.array([len(f) for f in faces], int)}


def joined(obj):
    """(points, faces) of a game head: seams closed, triangles joined to quads as far as it goes."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.join_triangles(
        bm, faces=bm.faces, angle_face_threshold=math.radians(60), angle_shape_threshold=math.pi, topology_influence=1.2
    )
    bm.verts.index_update()
    out = np.array([v.co for v in bm.verts]), [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return out


def gathered(objects, keys=()):
    """(points, faces) of all objects with their modifiers; `keys` names shape keys that are switched on."""
    graph, points, faces, ahead = bpy.context.evaluated_depsgraph_get(), [], [], 0
    for obj in objects:
        own = obj.evaluated_get(graph)
        mesh = own.to_mesh()
        if mesh is None:
            continue
        turn = np.array(own.matrix_world)
        p = np.array([v.co for v in mesh.vertices]).reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        points.append(p)
        faces += [[v + ahead for v in q.vertices] for q in mesh.polygons]
        ahead += len(p)
        own.to_mesh_clear()
    return (np.concatenate(points) if points else np.empty((0, 3))), faces


def read(path, name=None):
    bpy.ops.wm.open_mainfile(filepath=str(Path(path).resolve()), load_ui=False, use_scripts=False)
    if name:
        points, faces = joined(bpy.data.objects[name])
        return {"points": points, "objects": 1} | packed(faces)
    shown = [
        o for o in bpy.context.scene.objects
        if o.type == "MESH" and not o.hide_render and "mrelay_cover" not in o and len(o.data.polygons)
    ]  # fmt: skip
    if not shown:  # a moment of asset.keep holds the objects without a scene
        shown = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons)]
        for o in shown:
            bpy.context.scene.collection.objects.link(o)
    if not shown:
        raise ValueError("no mesh in this file")
    out = {"objects": len(shown)}
    for m in (m for o in shown for m in o.modifiers):
        m.show_viewport = m.show_viewport or m.show_render
    bpy.context.view_layer.update()
    points, faces = gathered(shown)
    out |= {"points": points} | packed(faces)
    for m in (m for o in shown for m in o.modifiers if m.type in SMOOTH):
        m.show_viewport = False
    bpy.context.view_layer.update()
    points, faces = gathered(shown)
    out |= {"cage_points": points} | {f"cage_{k}": v for k, v in packed(faces).items()}
    for key in ("jawOpen", "eyeBlink"):
        blocks = [b for o in shown if o.data.shape_keys for b in o.data.shape_keys.key_blocks if b.name == key]
        if not blocks:
            continue
        was = [b.value for b in blocks]
        states = []
        for value in (0.0, 1.0):
            for b in blocks:
                b.value = value
            bpy.context.view_layer.update()
            states.append(gathered(shown)[0])
        for b, v in zip(blocks, was, strict=True):
            b.value = v
        out |= {f"{key}_rest": states[0], f"{key}_moved": states[1]}
    return out


def voxel(source, target, size):
    obj = made(source)
    thick = obj.modifiers.new("thick", "SOLIDIFY")  # a shell has no inside to fill
    thick.thickness, thick.offset = 0.004, -1
    cubes = obj.modifiers.new("cubes", "REMESH")
    cubes.mode, cubes.voxel_size = "VOXEL", size
    points, faces = gathered([obj])
    np.savez_compressed(target, points=points, **packed(faces))


def made(source):
    """The mesh of a file as the object Head in an empty scene."""
    bpy.ops.wm.read_homefile(use_empty=True)
    with np.load(source) as q:
        points, faces = q["points"], np.split(q["corners"], np.cumsum(q["sizes"])[:-1])
    mesh = bpy.data.meshes.new("Head")
    mesh.from_pydata(points.tolist(), [], [f.tolist() for f in faces])
    obj = bpy.data.objects.new("Head", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def write(source, path):
    made(source)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(path).resolve()))


if __name__ == "__main__":
    what, source, target, *name = sys.argv[1:]
    if what == "read":
        np.savez_compressed(target, **read(source, *name))
    elif what == "all":
        for n, file in enumerate([target, *name]):
            try:
                np.savez_compressed(Path(source) / f"{n}.npz", **read(file))
            except (ValueError, RuntimeError) as error:
                print(file, error)
    elif what == "voxel":
        voxel(source, target, float(name[0]))
    elif what == "write":
        write(source, target)
    else:
        sys.exit(__doc__)
