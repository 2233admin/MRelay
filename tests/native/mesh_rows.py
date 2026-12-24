# SPDX-License-Identifier: GPL-3.0-only
import sys,bpy,bmesh,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp,mesh_trial
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
cube=ctx.object
n=cube.name
base=cube.data
run('edge_flags',target=n,edges=[0],weight=.4,seam=True)
assert abs(cube.data.attributes['bevel_weight_edge'].data[0].value-.4)<1e-5
run('edge_flags',target=n,edges=[0],clear=True)
assert cube.data.attributes['bevel_weight_edge'].data[0].value==0 and not cube.data.edges[0].use_seam
run('stash',target=n,action='save',name='square')
run('chamfer',target=n,edges=[0],width=.1)
run('stash_slot',target=n,index=0)
assert len(cube.data.polygons)==6
run('stash_slot',target=n,index=0)
assert len(cube.data.polygons)==7
run('stash_slot',target=n,index=0,action='restore')
run('stash_slot',target=n,index=0,action='drop')
run('save_plug',source=n,name='Inset')
run('plug_library',action='add',label='Alpha')
run('plug_library',action='add',label='Beta')
run('plug_library',action='assign',label='Alpha',names=['Inset'])
run('plug_library',action='move',label='Beta',index=0)
run('plug_library',action='rename',label='Alpha',new_label='Main')
run('plug_props',name='Inset',properties={'author':'test'})
assert run('plug_entry',library='Main',name='Inset')['props']['author']=='test'
run('plug_props',name='Inset',clear=True)
assert run('plug_entry',library='Main',name='Inset')['props']=={}
face=max(cube.data.polygons,key=lambda p:p.normal.z).index
run('plug_entry',library='Main',name='Inset',action='insert',target=n,face=face,scale=.25)
run('conform_plug',target=n,name='Inset',face=face,scale=.2,sink=.1,mode='PLACE')
run('conform_plug',target=n,name='Inset',face=face,scale=.2,sink=.1,mode='DIFFERENCE')
assert len(cube.data.polygons)>6
mesh_trial.swap(cube)
run('plug_entry',library='Main',name='Inset',action='delete')
run('plug_library',action='reload')
run('plug_library',action='remove',label='Beta')
run('plug_library',action='clear')
assert not run('plugs')['entries']
p=run('quick_patch',bottom=[(0,0,0),(.1,0,0),(1,0,0)],top=[(0,1,0),(1,1,0)],left=[(0,0,0),(0,1,0)],right=[(1,0,0),(1,1,0)],subdivisions=4,offset=.1)
patch=bpy.data.objects[p['object']]
assert len(patch.data.polygons)==16 and abs(patch.data.vertices[0].co.z-.1)<1e-6
assert len(run('trace_edges',target=patch.name,edge=0,min_angle=170,limit=4)['indices'])==4
assert len(run('trace_edges',target=patch.name,edge=0,min_angle=170,limit=2)['indices'])==2
bpy.ops.mesh.primitive_cube_add(size=2.2)
ref=ctx.object
for mode in ('ray','nearest','vertex'):
    run('wrap_surface',target=n,source=ref.name,vertices=[0],mode=mode,limit=.4,amount=.5)
    mesh_trial.swap(cube)
try:run('wrap_surface',target=n,source=ref.name,vertices=[0],mode='nearest',limit=.0001)
except ValueError:pass
else:raise AssertionError('miss not detected')
bm=bmesh.new()
bm.from_mesh(cube.data)
bm.faces.ensure_lookup_table()
bmesh.ops.triangulate(bm,faces=[bm.faces[face]])
bm.to_mesh(cube.data)
bm.free()
cube.data.update()
ids=[p.index for p in cube.data.polygons if p.normal.z>.9]
run('flatten_region',target=n,faces=ids,mode='first',dissolve=True)
assert len(cube.data.polygons)==6
def fresh():
    bpy.ops.mesh.primitive_cube_add()
    return ctx.object
o=fresh()
f=run('chamfer_edges',target=o.name,edges=[0],measure='WIDTH',width=.2,sharp=True,seam=True)['faces']
assert len(f)==1 and sum(e.use_seam for e in o.data.edges)==4
face=o.data.polygons[f[0]]
assert abs(face.area-.4)<1e-5
axes=[i for i,c in enumerate(face.normal) if abs(c)>.2]
radius=.2/math.sqrt(2)
f=run('profile_band',target=o.name,faces=f,segments=6,profile='arc')['faces']
assert len(f)==6
for i in {v for j in f for v in o.data.polygons[j].vertices}:
    d=math.sqrt(sum((abs(o.data.vertices[i].co[k])-1+radius)**2 for k in axes))
    assert abs(d-radius)<1e-5
f=run('profile_band',target=o.name,faces=f,mode='refuse',segments=4,profile='bezier',bias=.2,width_a=.75,width_b=1.25)['faces']
assert len(f)==4
f=run('profile_band',target=o.name,faces=f,mode='chamfer',smooth=False)['faces']
assert len(f)==1
for ind,dist in [(True,-.2),(False,-.2),(False,.1)]:
    o=fresh()
    r=run('offset_region',target=o.name,faces=[0,1],distance=dist,depth=.03,individual=ind)
    assert len(r['border'])>=6
MRelay.unregister()
print('MESH ROWS PASS')
