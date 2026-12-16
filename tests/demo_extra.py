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
bpy.ops.object.select_all(action='DESELECT')
for o in ctx.scene.objects:
    o.hide_set(True)
for i,mode in enumerate(('unfuse','refuse','unbevel','width','resample','perimeter','mirror')):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16)
    o=ctx.object
    top=[e.index for e in o.data.edges if all(o.data.vertices[k].co.z>.9 for k in e.vertices)]
    assert trial.bevel(ctx,o,top,.36,4)['passed']
    ids=[p.index for p in o.data.polygons if .001<abs(p.normal.z)<.99999]
    for p in o.data.polygons:p.select=p.index in ids
    if mode=='resample':
        for v in o.data.vertices:
            if .64<v.co.z<.9999:v.co.z=.64+.36*((v.co.z-.64)/.36)**2
    hs.snapshot(o,'输入')
    if mode=='perimeter':
        fn=lambda:hs.perimeter(ctx,o,[max(o.data.polygons,key=lambda p:p.normal.z).index],.09)
    elif mode=='mirror':
        fn=lambda:hs.mirror_half(ctx,o,direction='POSITIVE_Z')
    else:
        fn=lambda:hs.band_edit(ctx,o,ids,mode,segments=8,tension=1.3,factor=.45)
    pair(o,str(i+1)+' '+mode,(i-3)*2.55,fn)
    hs.snapshot(o,'输出')
    for ob in ctx.scene.objects:
        if ob.name.startswith(str(i+1)+' '+mode) and ob!=o and hs.PREFIX+'输入' in ob:
            del ob[hs.PREFIX+'输入']
bpy.ops.object.select_all(action='DESELECT')
for a in ctx.screen.areas:
    if a.type=='VIEW_3D':
        s=a.spaces.active
        s.overlay.show_wireframes=True
        s.overlay.show_floor=False
        s.shading.show_cavity=True
        s.region_3d.view_distance=22
        s.region_3d.view_rotation=(.92388,.382683,0,0)
        s.region_3d.view_perspective='ORTHO'
ctx.tool_settings.mesh_select_mode=(False,False,True)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[-1]).resolve()),relative_remap=False)
