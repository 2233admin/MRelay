# SPDX-License-Identifier: GPL-3.0-only
"""Run with a factory-startup Blender 5.3 background process."""
from pathlib import Path
import sys
import bpy  # first: with the bpy module, bmesh only exists after it
import bmesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.part_geometry import build_parts
from MRelay.automation.geometry_gate import inspect

assert bpy.app.background
ctx = bpy.context
collection = bpy.data.collections.new("New design")
ctx.scene.collection.children.link(collection)
palette = {"dark":"#314765", "leaf":"#E1AC35"}
body = dict(id="Hull", kind="loft", material="dark", sides=8,
            rings=[[0,0,0,.56,.38], [0,0,.8,.68,.5], [.05,0,1,.48,.35]])
branch = dict(id="Ribbon", kind="strand", material="leaf", mirror=True,
              part="L", mirror_part="R", sides=10,
              rings=[[1,0,0,.08,.07], [1.32,0,.18,.11,.09], [1.45,.03,.67,.08,.07]])
star = dict(id="Badge", kind="outline", material="leaf", thickness=.06, y=-1,
            points=[[0,0],[.3,.1],[.5,0],[.4,.4],[.08,.3]])
selected = list(ctx.selected_objects)
result = build_parts(collection,[body,branch,star],palette)
ctx.view_layer.update()
assert list(ctx.selected_objects) == selected
assert [o["design_id"] for o in result] == ["Hull","Ribbon","Ribbon.mirror","Badge"]
assert [o["part"] for o in result] == ["root","L","R","root"]
assert result[2].active_material == result[3].active_material
for left, right in zip(result[1].data.vertices,result[2].data.vertices):
    assert left.co.x == -right.co.x and left.co.yz == right.co.yz
report = inspect(ctx, result, True)
assert report["passed"] and report["triangles"] == 172, report
for obj in result:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    assert all(e.is_contiguous for e in bm.edges)
    assert bm.calc_volume(signed=True) > 0
    bm.free()


def snapshot():
    return tuple(tuple(item.as_pointer() for item in group) for group in
                 (bpy.data.objects,bpy.data.meshes,bpy.data.materials,collection.objects))


def reject(parts, colors=palette, destination=collection):
    before = snapshot()
    try:
        build_parts(destination,parts,colors)
    except (ValueError, AttributeError):
        pass
    else:
        raise AssertionError("Rejected input was accepted")
    assert snapshot() == before


for invalid in [
    dict(body, sides=True), dict(body, rings=[[0,0,1,.1,.1]]*2),
    dict(body, rings=[[float('nan'),0,0,.1,.1],[0,0,.3,.1,.1]]),
    dict(body, rings=[[0,0,0,.1,.1],[0,0,.3,-.1,.1]]),
    dict(star, points=[[0,0],[1,1],[1,0],[0,1]]),
    dict(star, thickness=0), dict(star, mirror=1), dict(star, material="missing"),
    dict(branch, rings=[[0,0,0,.1,.1],[0,1,0,.1,.1],[0,0,0,.1,.1]]),
    dict(branch, script="ignored"), dict(branch, id="../bad"),
    dict(body, kind="unknown"), dict(body, part=""),
]:
    reject([invalid])
reject([body,body])
reject([branch,dict(body,id="Ribbon.mirror")])
reject([body],{"dark":"#fff"})
reject([dict(body,sides=48,mirror=True,rings=[[0,0,z,.1,.1] for z in range(96)])])
# Simulate a failed link after allocation, preserving pre-existing materials and meshes.
reject([body,star],destination=None)
print("PART_GEOMETRY_PASS")
