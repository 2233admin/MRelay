# SPDX-License-Identifier: GPL-3.0-only
import bpy,bmesh,sys,math
from mathutils import Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp,extra_mesh as xm,hard_surface as hs
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],str(r)[:320]
    return r['operation']
def cube(loc=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    return ctx.object
def vol(obj):
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    v=bm.calc_volume(signed=True)
    bm.free()
    return v
a=ctx.object
b=cube((3,2,0))
b.rotation_euler.z=.8
c=cube((-2,1,3))
run('stash',target=a.name,action='save',name='before')
run('frame_stashes',targets=[b.name,c.name],source=a.name,names=['before'],prefix='fr_')
for obj in (b,c):
    assert (obj.matrix_world@obj[hs.PREFIX+'fr_before'].vertices[0].co-a.data.vertices[0].co).length<1e-5
run('frame_stashes',targets=[b.name,c.name],names=['fr_before'],action='drop')
assert not hs.snapshots(b) and not hs.snapshots(c) and hs.snapshots(a)
run('plug_origin',source=b.name,anchor=c.name,name='custom',author='A',category='B')
part=ctx.scene[xm._plug_key('custom')]
assert (c.matrix_world@part.vertices[0].co-b.matrix_world@b.data.vertices[0].co).length<1e-5
part['mr_insert_info']='{"author":1}'
try:run('plug_origin',name='custom',role='validate')
except ValueError:pass
else:raise AssertionError('Bad author')
mat=bpy.data.materials.new('Unique')
mat.use_nodes=True
img=bpy.data.images.new('Img',4,4)
for i in range(2):mat.node_tree.nodes.new('ShaderNodeTexImage').image=img
a.data.materials.clear()
a.data.materials.append(mat)
d=a.copy()
ctx.collection.objects.link(d)
run('independent_mesh',target=d.name,images=True)
images=[n.image for n in d.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE']
assert d.data!=a.data and d.data.materials[0]!=mat and images[0]==images[1]!=img
print('STASH PLUG UNIQUE PASS')
o=cube()
bpy.ops.object.mode_set(mode='EDIT')
assert len(run('edit_counts',target=o.name,domain='faces',compare='greater',count=3)['indices'])==6
assert len(run('edit_counts',target=o.name,domain='vertices',compare='less',count=4)['indices'])==8
assert len(run('edit_counts',target=o.name,domain='vertices',action='subtract',count=3)['indices'])==0
bpy.ops.object.mode_set(mode='OBJECT')
bm=bmesh.new()
bm.from_mesh(o.data)
bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if abs(f.normal.z)>.9])
bm.to_mesh(o.data)
bm.free()
o.data.update()
diags=[e.index for e in o.data.edges if (o.data.vertices[e.vertices[0]].co-o.data.vertices[e.vertices[1]].co).length>2.5]
assert len(diags)==2
r=run('corner_batch',target=o.name,indices=diags)
assert len(r['edges'])==2 and all(o.data.edges[i].use_seam and o.data.edges[i].use_edge_sharp for i in r['edges'])
ids=[next(f.index for f in o.data.polygons if f.normal.z*sign>.9) for sign in [1,-1]]
r=run('corner_batch',target=o.name,indices=ids,mode='quad',bias=.2)
assert len(r['edges'])==6 and abs(vol(o)-8)<1e-5
print('EDIT CORNER PASS')
o=cube()
loops=[e.index for e in o.data.edges if abs(o.data.vertices[e.vertices[0]].co.z-o.data.vertices[e.vertices[1]].co.z)<.001]
r=run('chain_profile',target=o.name,edges=loops,mode='circle',radii=[1,1.2],strength=1.)
assert r['chains']==2 and {round(v.co.xy.length,2) for v in o.data.vertices}=={1.,1.2}
v=o.data.vertices[0].co.copy()
for mode in ['relax','fair']:
    p=o.data.vertices[1].co.copy()
    r=run('chain_profile',target=o.name,edges=loops,mode=mode,pins=[0],iterations=1)
    assert r['chains']==2 and (o.data.vertices[0].co-v).length<1e-6 and (o.data.vertices[1].co-p).length>1e-4
o=cube()
grouped={}
for i in loops:
    e=o.data.edges[i]
    grouped.setdefault(o.data.vertices[e.vertices[0]].co.z,[]).append(i)
ids=[i for row in grouped.values() for i in row[:3]]
r=run('chain_profile',target=o.name,edges=ids,mode='space',power=1.3,strength=.5)
assert r['chains']==2 and any(abs(v.co.x)<.99 or abs(v.co.y)<.99 for v in o.data.vertices)
print('CHAINS PASS')
o=cube()
loop=[(-.5,-.5,1),(.5,-.5,1),(.5,.5,1),(-.5,.5,1)]
run('tapered_cut',target=o.name,loop=loop,width=.1,bottom_width=.04,depth=.25)
assert 7.91<vol(o)<7.962,vol(o)
r=run('plane_mirror',target=b.name,point=[0,0,0],normal=[1,1,0],uv_flip='U')
mirror=bpy.data.objects[r['object']]
center=sum((mirror.matrix_world@v.co for v in mirror.data.vertices),Vector())/8
assert (center-Vector((-2,-3,0))).length<1e-5 and abs(vol(mirror)-8)<1e-5
o=cube()
run('plane_mirror',target=o.name,mode='symmetry',point=[.2,0,0],normal=[1,0,0])
assert abs(vol(o)-9.6)<1e-4,vol(o)
print('GROOVE MIRROR PASS')
o=cube()
col=bpy.data.collections.new('Tools')
ctx.scene.collection.children.link(col)
for x in [-.5,.5]:
    tool=cube((x,0,0))
    tool.scale=(.2,.25,2)
    col.objects.link(tool)
run('collection_csg',target=o.name,collection=col.name)
r=run('collection_csg',target=o.name,collection=col.name,action='duplicate')
other=bpy.data.collections[r['collection']]
assert other!=col and len(other.objects)==2 and all(t.data!=s.data for t,s in zip(other.objects,col.objects))
r=run('collection_csg',target=o.name,collection=col.name,action='apply')
out=bpy.data.objects[r['object']]
assert abs(vol(out)-7.2)<1e-4 and len(o.modifiers)==1 and not out.modifiers,vol(out)
MRelay.unregister()
print('REFINE ROWS PASS')
