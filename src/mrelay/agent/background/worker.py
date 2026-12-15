# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/background_blender_worker.py (fixed build script; it reads one
# validated spec file and writes one .blend). Run only as: blender -b -P worker.py -- spec.json out.blend
"""Runs inside a background Blender process. Imports only the pure geometry and build logic from the
package root (no add-on __init__ runs), re-validates the spec, builds the primitives and saves the file."""

import pathlib
import sys

# bpy first: the wheel registers bmesh only after bpy has been imported.
import bpy

# isort: split
import bmesh
from mathutils import Matrix

_PACKAGE = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PACKAGE))

from agent.build import logic as build  # noqa: E402
from geometry import logic as geometry  # noqa: E402


def _primitive(shape: str, size):
    bm = bmesh.new()
    try:
        if shape == "box":
            bmesh.ops.create_cube(bm, size=1)
        elif shape == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.5)
        elif shape in {"cylinder", "cone"}:
            bmesh.ops.create_cone(
                bm,
                segments=32,
                cap_ends=True,
                cap_tris=False,
                radius1=0.5,
                radius2=0.5 if shape == "cylinder" else 0,
                depth=1,
            )
        else:
            vertices, faces = geometry.torus_mesh()
            verts = [bm.verts.new(v) for v in vertices]
            for face in faces:
                bm.faces.new([verts[i] for i in face])
        bm.transform(Matrix.Diagonal((*size, 1.0)))
        mesh = bpy.data.meshes.new("primitive")
        bm.to_mesh(mesh)
        return mesh
    finally:
        bm.free()


def main() -> None:
    spec_path, out_path = sys.argv[sys.argv.index("--") + 1 : sys.argv.index("--") + 3]
    items = build.parse_items(pathlib.Path(spec_path).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for item in items:
        mesh = _primitive(item.shape, item.size)
        mesh.name = item.name
        obj = bpy.data.objects.new(item.name, mesh)
        obj.location = item.location
        obj.rotation_euler = item.rotation
        if item.color is not None:
            material = bpy.data.materials.new(name=f"{item.name}.material")
            base = material.node_tree.nodes.get("Principled BSDF") if material.node_tree else None
            if base is not None:
                base.inputs["Base Color"].default_value = (*item.color, 1.0)
            mesh.materials.append(material)
        target = scene.collection
        if item.collection:
            target = bpy.data.collections.get(item.collection)
            if target is None:
                target = bpy.data.collections.new(item.collection)
                scene.collection.children.link(target)
        target.objects.link(obj)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)


main()
