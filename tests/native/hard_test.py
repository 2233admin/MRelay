from pathlib import Path
import sys,bpy,bmesh
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import hard_surface as hs, mesh_trial as trial,geometry_gate as gate
ctx=bpy.context
obj=ctx.object
def select(ids):
    for f in obj.data.polygons:
        f.select=f.index in ids
def band():
    return [p.index for p in obj.data.polygons if max(map(abs,p.normal))<.999999]
def passed():
    r=gate.inspect(ctx,[obj],True)
    assert r['passed'],r
    return r['triangles']
base=obj.data
assert trial.bevel(ctx,obj,[0],.2,1)['passed']
chamfer=obj.data
select(band())
assert bpy.ops.mrelay.surface_fuse(segments=5,tension=1)=={'FINISHED'}
assert len(band())==5 and passed()==32,(band(),passed())
print('FUSE',passed())
select(band())
assert bpy.ops.mrelay.rebuild_bevel(segments=3,width=.1)=={'FINISHED'}
assert len(band())==3 and passed()==24
print('REBUILD',passed())
trial.swap(obj)
assert len(band())==5
obj.data=base
bm=bmesh.new()
bm.from_mesh(base)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
obj.data=base.copy()
bm.to_mesh(obj.data)
bm.free()
select(range(12))
assert bpy.ops.mrelay.boolean_cleanup()=={'FINISHED'}
assert len(obj.data.polygons)==6 and passed()==12
print('CLEAN',passed())
old=obj.data
try:hs.rebuild(ctx,obj,[],.1)
except ValueError:pass
else:raise AssertionError()
assert obj.data==old
bpy.ops.mesh.primitive_cube_add(size=1,location=(.9,0,0))
cut=ctx.object
ctx.view_layer.objects.active=obj
mod=obj.modifiers.new('Cut','BOOLEAN')
mod.operation='DIFFERENCE'
mod.object=cut
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(cut,do_unlink=True)
bm=bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
bm.to_mesh(obj.data)
bm.free()
n=len(obj.data.polygons)
r=hs.cleanup(ctx,obj,range(n))
assert r['passed'] and len(obj.data.polygons)<n,r
print('BOOLEAN',n,len(obj.data.polygons),passed())
bpy.ops.mesh.primitive_cylinder_add(vertices=16)
obj=ctx.object
top=[e.index for e in obj.data.edges if all(obj.data.vertices[i].co.z>.9 for i in e.vertices)]
assert trial.bevel(ctx,obj,top,.15,1)['passed']
def ring():
    return [p.index for p in obj.data.polygons if .001 < abs(p.normal.z) < .99999]
assert len(ring())==16
r=hs.fuse(ctx,obj,ring(),segments=4)
assert r['passed'] and len(ring())==64,r
print('RING FUSE',passed())
r=hs.rebuild(ctx,obj,ring(),width=.08,segments=2)
assert r['passed'] and len(ring())==32,r
print('RING REBUILD',passed())
orig=obj.data
backup=obj[trial.STASH]
bpy.ops.mesh.primitive_plane_add()
obj.select_set(True)
r=hs.rebuild(ctx,obj,ring(),width=.06,segments=4)
assert not r['passed'] and obj.data==orig and obj[trial.STASH]==backup
print('ROLLBACK PASS')

for circular in (False,True):
    if circular:
        bpy.ops.mesh.primitive_cylinder_add(vertices=16)
        obj=ctx.object
        edges=[e.index for e in obj.data.edges if all(obj.data.vertices[i].co.z>.9 for i in e.vertices)]
        strip=ring
    else:
        bpy.ops.mesh.primitive_cube_add()
        obj=ctx.object
        edges=[0]
        strip=band
    initial=passed()
    assert trial.bevel(ctx,obj,edges,.16,4)['passed']
    for mode,n in [('width',4),('resample',4),('refuse',6),('unfuse',1),('unbevel',0)]:
        select(strip())
        source=obj.data
        assert bpy.ops.mrelay.band_edit(mode=mode,factor=.75,segments=6)=={'FINISHED'},mode
        assert len(strip())==len(edges)*n,(mode,len(strip()))
        assert obj[trial.STASH]==source
        print(mode,circular,passed())
    assert passed()==initial
    select([max(obj.data.polygons,key=lambda p:p.normal.z).index])
    assert bpy.ops.mrelay.perimeter(width=.03)=={'FINISHED'}
    assert passed()>initial
    print('PERIMETER',circular,passed())

import tempfile
bpy.ops.mesh.primitive_cube_add()
obj=ctx.object
for v in obj.data.vertices:
    if v.co.x<0:v.co.x=-2
assert bpy.ops.mrelay.named_mesh(action='save',name='原始')=={'FINISHED'}
assert bpy.ops.mrelay.mirror_half(direction='NEGATIVE_X')=={'FINISHED'}
print('X RANGE',min(v.co.x for v in obj.data.vertices),max(v.co.x for v in obj.data.vertices))
assert max(v.co.x for v in obj.data.vertices)==2
hs.snapshot(obj,'mirrored')
assert len(hs.snapshots(obj))==2
with tempfile.TemporaryDirectory() as d:
    path=str(Path(d)/'named.blend')
    key=obj.name
    bpy.ops.wm.save_as_mainfile(filepath=path,relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=path)
    obj=bpy.data.objects[key]
    assert len(hs.snapshots(obj))==2
    hs.snapshot(obj,'原始','restore')
    assert max(v.co.x for v in obj.data.vertices)==1
    assert passed()==12
    trial.swap(obj)
    assert max(v.co.x for v in obj.data.vertices)==2
    hs.snapshot(obj,'mirrored','drop')
    assert list(hs.snapshots(obj))==['原始']
    print('NAMED PASS')

MRelay.unregister()
print('HARD PASS')
