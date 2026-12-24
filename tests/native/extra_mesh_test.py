import sys,bpy,bmesh
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import extra_mesh as ext,mesh_trial as t,hard_surface as h
ctx=bpy.context
base=ctx.object
def run(tool,**kwargs):
    r=ext.TOOLS[tool](ctx,**kwargs)
    assert r['passed'],r
    print(tool,'PASS')
    return r['operation']
def vol(o):
    bm=bmesh.new()
    bm.from_mesh(o.data)
    v=bm.calc_volume()
    bm.free()
    return v
def assert_vol(x):
    assert abs(vol(base)-x)<.0005,(vol(base),x)
    t.swap(base)
    assert abs(vol(base)-8)<1e-4
loop=[(-.5,-.5,1),(.5,-.5,1),(.5,.5,1),(-.5,.5,1)]
run('punch_direction',target=base.name,loop=loop)
assert_vol(6)
run('punch_direction',target=base.name,loop=loop,depth=.25,direction=(.2,0,-1))
assert_vol(8-.25/1.04**.5)
run('offset_cut',target=base.name,loop=loop,width=.1,depth=.25)
assert_vol(8-.36*.25)
run('punch_direction',target=base.name,loop=loop,preview=True)
assert abs(vol(base)-8)<1e-4
w=bpy.data.objects[run('wedge')['object']]
assert vol(w)>0
run('save_plug',source=w.name,name='profile')
assert run('plugs')['entries']['profile']==6
for mode in ['PLACE','DIFFERENCE','UNION']:
    r=run('insert_plug',target=base.name,name='profile',face=0,scale=.3,sink=.1,mode=mode)
    if mode!='PLACE':
        assert abs(vol(base)-8)>.001
        t.swap(base)
run('remove_plug',name='profile')
run('mark_loop',target=base.name,edges=[0])
assert base.data.edges[0].use_seam
t.swap(base)
h.snapshot(base,'old')
run('transfer_stashes',target=w.name,source=base.name,names=['old'])
assert 'old' in h.snapshots(w)
bpy.ops.mesh.primitive_cube_add(size=2.5)
other=ctx.object
run('conform',target=base.name,source=other.name,vertices=[0],amount=.25)
t.swap(base)
assert t.bevel(ctx,base,[0],.2,3)['passed']
idx=[p.index for p in base.data.polygons if max(map(abs,p.normal))<.999999]
axis=max(range(3),key=lambda i:abs(base[t.STASH].vertices[base[t.STASH].edges[0].vertices[0]].co[i]-base[t.STASH].vertices[base[t.STASH].edges[0].vertices[1]].co[i]))
run('variable_bevel',target=base.name,faces=idx,start_factor=.8,end_factor=1.1,axis='XYZ'[axis])
bpy.ops.mesh.primitive_cube_add()
base=ctx.object
face=max(base.data.polygons,key=lambda p:p.normal.z).index
run('offset',target=base.name,face=face,distance=-.2)
assert abs(base.data.polygons[face].area-2.56)<1e-5
t.swap(base)
bpy.ops.mesh.primitive_plane_add(size=1,location=(0,0,1))
src=ctx.object
def triangulate(obj):
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm,faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
triangulate(src)
run('punch_faces',target=base.name,source=src.name,faces=[0,1])
assert_vol(6)
run('punch_faces',target=base.name,faces=[face],depth=.25)
assert_vol(7)
run('punch_faces',target=base.name,source=src.name,faces=[0,1],depth=.4,preview=True)
assert abs(vol(base)-8)<1e-4
bpy.ops.mesh.primitive_cube_add(location=(.6,.6,.6))
tool=ctx.object
r=run('duplicate_boolean',target=base.name,source=tool.name)
assert vol(bpy.data.objects[r['object']])<8 and abs(vol(base)-8)<1e-4
other=base.copy()
ctx.collection.objects.link(other)
run('make_unique',target=other.name)
assert other.data!=base.data
triangulate(base)
edge=next(e.index for e in base.data.edges if (base.data.vertices[e.vertices[0]].co-base.data.vertices[e.vertices[1]].co).length>2.1)
run('turn_corner',target=base.name,edge=edge)
assert_vol(8)
run('quad_corner',target=base.name,face=0)
assert len(base.data.polygons)==17 and sum(len(p.vertices)==4 for p in base.data.polygons)==3
assert_vol(8)

bpy.ops.mesh.primitive_cube_add(location=(2,0,0))
obj=ctx.object
for mode,n in [('loop',1),('ring',4),('sharp',12),('planar',1),('linked',6),('sides',6),('valence',8),('boundary',0)]:
    r=run('mesh_select',target=obj.name,mode=mode,seed=0,count=3 if mode=='valence' else 4)
    assert len(r['indices'])==n,r
mirror=bpy.data.objects[run('real_mirror',target=obj.name)['object']]
assert abs(vol(mirror)-8)<.0001 and max((mirror.matrix_world@v.co).x for v in mirror.data.vertices)==-1
run('save_plug',source=obj.name,name='box')
run('validate_plug',name='box')

run('stash',target=obj.name,name='base',action='save')
assert 'base' in run('stash',target=obj.name)['entries']
run('chamfer',target=obj.name,edges=[0],width=.1)
run('stash',target=obj.name,name='base',action='restore')
assert len(obj.data.polygons)==6
i=max(obj.data.polygons,key=lambda f:f.normal.x).index
run('normal_straighten',target=obj.name,faces=[i])
assert obj.data.has_custom_normals
bpy.ops.mesh.primitive_cube_add(location=(3,0,0))
cut=ctx.object
run('live_boolean',target=obj.name,source=cut.name)
assert len(obj.modifiers)==1
result=bpy.data.objects[run('bake_boolean',target=obj.name)['object']]
assert abs(vol(result)-4)<1e-5 and not result.modifiers
assert abs(vol(obj)-8)<1e-5

MRelay.unregister()
print('EXTRA MESH PASS')
