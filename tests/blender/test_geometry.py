from math import isclose, radians

import bmesh
import bpy
import pytest
from mathutils import Vector

from mrelay.core.ops import REGISTRY


def _clear():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _add(shape, **kw):
    params = dict(
        shape=shape,
        size_x=1.0,
        size_y=2.0,
        size_z=3.0,
        pos_x=0.0,
        pos_y=0.0,
        pos_z=-1.0,
        rot_x=0.0,
        rot_y=0.0,
        rot_z=30.0,
        color_r=0.1,
        color_g=0.3,
        color_b=0.5,
    )
    params.update(kw)
    return bpy.ops.mrelay.geometry_add_primitive(**params)


def test_every_shape_is_watertight(enabled):
    _clear()
    cursor = bpy.context.scene.cursor
    cursor.location = (1, 2, 3)
    for i, shape in enumerate(("box", "sphere", "cylinder", "cone", "torus")):
        assert _add(shape, pos_x=i * 2.0) == {"FINISHED"}
        ob = bpy.context.active_object
        assert ob.type == "MESH" and ob.is_editable and ob.data.users == 1
        assert (ob.location - Vector((1 + i * 2, 2, 2))).length < 1e-5
        assert isclose(ob.rotation_euler.z, radians(30), abs_tol=1e-5)
        assert (ob.dimensions - Vector((1, 2, 3))).length < 1e-4
        assert (Vector(ob.active_material.diffuse_color[:3]) - Vector((0.1, 0.3, 0.5))).length < 1e-5
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        assert all(edge.is_manifold for edge in bm.edges)
        assert bm.calc_volume(signed=True) > 0
        assert min(face.calc_area() for face in bm.faces) > 0
        bm.free()


def test_invalid_primitive_leaves_scene_unchanged(enabled):
    def counts():
        return len(bpy.data.meshes), len(bpy.data.objects), len(bpy.data.materials)

    before = counts()
    selected = set(bpy.context.selected_objects)
    params = dict(
        shape="box",
        size_x=1.0,
        size_y=1.0,
        size_z=1.0,
        pos_x=0.0,
        pos_y=0.0,
        pos_z=0.0,
        rot_x=0.0,
        rot_y=0.0,
        rot_z=0.0,
        color_r=0.5,
        color_g=0.5,
        color_b=0.5,
    )
    for bad in (dict(shape="pyramid"), dict(size_x=0.0), dict(color_r=1.1), dict(pos_z=float("nan"))):
        result = REGISTRY.invoke("geometry.add_primitive", {**params, **bad}, bpy.context, actor="agent")
        assert not result.ok
        assert counts() == before and set(bpy.context.selected_objects) == selected


def test_modifiers_on_active_mesh(enabled):
    _clear()
    bpy.context.scene.cursor.location = (0, 0, 0)
    bpy.ops.mesh.primitive_cube_add()
    cutter = bpy.context.active_object
    bpy.ops.mesh.primitive_cube_add(location=(1, 1, 1))
    target = bpy.context.active_object
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.geometry_add_modifier(kind="BOOLEAN")
    cutter.select_set(True)
    assert bpy.ops.mrelay.geometry_add_modifier(kind="BOOLEAN") == {"FINISHED"}
    assert target.modifiers[-1].object == cutter and cutter.hide_render
    assert cutter.display_type == "WIRE"
    for kind in ("MIRROR", "BEVEL", "ARRAY", "SOLIDIFY"):
        assert bpy.ops.mrelay.geometry_add_modifier(kind=kind, axis="Z") == {"FINISHED"}
        assert target.modifiers[-1].type == kind
    assert tuple(target.modifiers[1].use_axis) == (False, False, True)
    assert target.modifiers[3].relative_offset_displace[2] > 1
    assert len(target.data.vertices) == 8


def test_array_copies_limit(enabled):
    op = REGISTRY.get("geometry.add_modifier")
    assert op.validate({"kind": "ARRAY", "copies": 256})["copies"] == 256
    with pytest.raises(ValueError, match="above 256"):
        op.validate({"kind": "ARRAY", "copies": 257})
