# SPDX-License-Identifier: GPL-3.0-only
"""blender --background --factory-startup --python-exit-code 1 --python tests/test_modeling.py"""
from pathlib import Path
import sys
import bpy
import bmesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MRelay" / "geometry"))
import modeling

ctx = bpy.context
modeling.register()
ctx.scene.cursor.location = (1,2,3)

from math import isclose, radians
from mathutils import Vector
parts = [dict(shape=shape, size=[1,2,3], position=[i*2,0,-1],
              rotation=[0,0,30],color=[.1,.3,.5])
         for i,shape in enumerate(('box','sphere','cylinder','cone','torus'))]
objects=modeling.generate(ctx,parts)
assert len(objects)==5 and ctx.active_object==objects[0]
assert set(ctx.selected_objects)==set(objects)
for i,ob in enumerate(objects):
    assert ob.type=='MESH' and ob.is_editable and ob.data.users==1
    assert (ob.location-Vector((1+i*2,2,2))).length<1e-5
    assert isclose(ob.rotation_euler.z,radians(30),abs_tol=1e-5)
    assert (ob.dimensions-Vector((1,2,3))).length<1e-4
    assert (Vector(ob.active_material.diffuse_color[:3])-Vector((.1,.3,.5))).length<1e-5
    bm=bmesh.new()
    bm.from_mesh(ob.data)
    assert all(edge.is_manifold for edge in bm.edges)
    assert bm.calc_volume(signed=True)>0
    assert min(face.calc_area() for face in bm.faces)>0
    bm.free()
counts = lambda: (len(bpy.data.meshes), len(bpy.data.objects), len(bpy.data.materials))
before=counts()
for change in [dict(shape=''),dict(size=[0,1,1]),dict(position=[0,1,float('nan')]),
               dict(color=[0,1,1.1]),dict(rotation=[True,0,0]),dict(extra='')]:
    try:
        modeling.generate(ctx,[parts[0],dict(parts[1],**change)])
        raise AssertionError(change)
    except ValueError:
        pass
    assert before==counts() and set(ctx.selected_objects)==set(objects)
assert bpy.ops.mrelay.generate_model()=={'FINISHED'}
assert tuple(ctx.active_object.location)==(1,2,3)
bpy.ops.mesh.primitive_cube_add()
cutter = ctx.active_object
bpy.ops.mesh.primitive_cube_add(location=(1,1,1))
target = ctx.active_object
assert bpy.ops.mrelay.modifier(kind="BOOLEAN") == {"CANCELLED"}
cutter.select_set(True)
assert bpy.ops.mrelay.modifier(kind="BOOLEAN") == {"FINISHED"}
assert target.modifiers[-1].object == cutter and cutter.hide_render
assert cutter.display_type == "WIRE"
ctx.scene.mrelay_model.axis = "Z"
for kind in ("MIRROR", "BEVEL", "ARRAY", "SOLIDIFY"):
    assert bpy.ops.mrelay.modifier(kind=kind) == {"FINISHED"}
    assert target.modifiers[-1].type == kind
assert tuple(target.modifiers[1].use_axis) == (False, False, True)
assert target.modifiers[3].relative_offset_displace[2] > 1
assert len(target.data.vertices)==8
modeling.unregister()
modeling.register()
modeling.unregister()
print("MODEL TEST PASS")

