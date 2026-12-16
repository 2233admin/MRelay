from pathlib import Path
import sys,bpy,bmesh
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import MRelay
MRelay.register()
from MRelay.automation import hard_surface as hs, mesh_trial as trial
ctx=bpy.context
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
def pair(o,name,x,fn):
    o.location.x=x
    o.name=name+' · 处理后'
    old=o.copy()
    old.data=o.data.copy()
    if trial.STASH in old:del old[trial.STASH]
    ctx.collection.objects.link(old)
    old.name=name+' · 处理前'
    old.location.y=1.6
    o.location.y=-1.6
    ctx.view_layer.update()
    assert fn()['passed']
    print(name,len(old.data.polygons),len(o.data.polygons))
bpy.ops.mesh.primitive_cube_add()
o=ctx.object
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,-.85,.8))
cut=ctx.object
ctx.view_layer.objects.active=o
m=o.modifiers.new('cut','BOOLEAN')
m.operation='DIFFERENCE'
m.object=cut
bpy.ops.object.modifier_apply(modifier=m.name)
bpy.data.objects.remove(cut,do_unlink=True)
bm=bmesh.new()
bm.from_mesh(o.data)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
bm.to_mesh(o.data)
bm.free()
o.select_set(True)
pair(o,'01 布尔清理',-3,lambda:hs.cleanup(ctx,o,range(len(o.data.polygons))))
for idx in (1,2):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24)
    o=ctx.object
    top=[e.index for e in o.data.edges if all(o.data.vertices[i].co.z>.9 for i in e.vertices)]
    assert trial.bevel(ctx,o,top,.35,1 if idx==1 else 6)['passed']
    ids=[f.index for f in o.data.polygons if .001<abs(f.normal.z)<.99999]
    for f in o.data.polygons:f.select=f.index in ids
    if idx==1:pair(o,'02 曲面融合',0,lambda:hs.fuse(ctx,o,ids,6,1.2))
    else:pair(o,'03 倒角重建',3,lambda:hs.rebuild(ctx,o,ids,.15,2))
bpy.ops.object.select_all(action='DESELECT')
for a in ctx.screen.areas:
    if a.type=='VIEW_3D':
        s=a.spaces.active
        s.overlay.show_wireframes=True
        s.overlay.show_floor=False
        s.shading.show_cavity=True
        s.region_3d.view_distance=12
        s.region_3d.view_rotation=(.92388,.382683,0,0)
        s.region_3d.view_perspective='ORTHO'
ctx.tool_settings.mesh_select_mode=(False,False,True)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[-1]).resolve()),relative_remap=False)
