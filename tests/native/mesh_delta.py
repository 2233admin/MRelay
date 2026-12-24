import sys,bpy,bmesh,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp, mesh_trial as mt,extra_mesh as xm
ctx=bpy.context
def run(tool,**args):
    r=mp.step(ctx,tool,**args)
    assert r['passed'],r
    print(tool,'PASS')
    return r['operation']
cube=ctx.object
base=cube.data
for n in (1,3):
    assert mt.bevel(ctx,cube,[0],.2,n)['passed']
    ids=[p.index for p in cube.data.polygons if max(map(abs,p.normal))<.9999]
    saved=cube.data
    try:run('variable_fillet',target=cube.name,faces=ids,start_radius=5.)
    except ValueError:pass
    else:raise AssertionError('oversized fillet')
    assert cube.data==saved
    for end in (.12,0):
        saved=cube.data
        op=run('variable_fillet',target=cube.name,faces=ids,start_radius=.21,end_radius=end)
        assert op['washout']==(end==0)
        assert op['radii']==[.21,end]
        if end==0:
            assert sum(len(p.vertices)==3 for p in cube.data.polygons)==6
        mt.swap(cube)
        assert cube.data==saved
    cube.data=base
bpy.ops.mesh.primitive_cylinder_add(vertices=12)
c=ctx.object
ids=[e.index for e in c.data.edges if all(c.data.vertices[i].co.z>.9 for i in e.vertices)]
assert mt.bevel(ctx,c,ids,.12,1)['passed']
band=[p.index for p in c.data.polygons if .001<abs(p.normal.z)<.99999]
prior=c.data
run('variable_fillet',target=c.name,faces=band,start_radius=.08)
mt.swap(c)
assert c.data==prior
cyc=run('variable_fillet',target=c.name,faces=band,start_radius=.05,end_radius=.11)
assert cyc['cyclic'] and len(cyc['radii'])==12 and abs(cyc['radii'][6]-.11)<1e-5
assert abs(cyc['radii'][1]-cyc['radii'][-1])<1e-5
print('CYCLIC PASS')
bpy.ops.mesh.primitive_cube_add()
o=ctx.object
bm=bmesh.new()
bm.from_mesh(o.data)
bm.verts.new(next(iter(bm.verts)).co.copy())
bm.to_mesh(o.data)
bm.free()
run('weld_near',target=o.name,vertices=list(range(9)))
assert len(o.data.vertices)==8
import json,copy
loop=[(-.5,-.5,1),(.5,-.5,1),(.5,.5,1),(-.5,.5,1)]
target=o.name
def preview():
    return run('punch_direction',target=target,loop=loop,depth=.5,preview=True)['object']
tool=preview()
o.location.x+=.2
try:run('finish_preview',source=tool,action='confirm')
except ValueError:pass
else:raise AssertionError('accepted stale')
run('finish_preview',source=tool,action='cancel')
assert not bpy.data.objects.get(tool)
o.location.x=0
tool=preview()
run('finish_preview',source=tool,action='confirm')
assert not bpy.data.objects.get(tool)
mt.swap(o)
run('save_plug',source=target,name='Cube')
run('save_plug',source=c.name,name='Cap')
payload=json.loads(json.dumps(run('pack_plugs',names=['Cube','Cap'])['payload']))
bad=copy.deepcopy(payload)
bad['parts'][1]['polygons'][0][0]=999999
before=len(bpy.data.meshes)
try:run('unpack_plugs',payload=bad,prefix='Trial')
except ValueError:pass
else:raise AssertionError('bad data')
assert len(bpy.data.meshes)==before and 'TrialCube' not in xm.plugs(ctx)['operation']['entries']
run('unpack_plugs',payload=payload,prefix='Test',library='Transferred')
assert run('pack_plugs',names=['TestCube'])['payload']['parts'][0]['uv']==payload['parts'][0]['uv']
assert len(ctx.scene[xm._plug_key('TestCube')].uv_layers)>0

# Four stations, non-uniform spacing, abrupt radius zero only at the last station.
mesh=bpy.data.meshes.new('RailTest')
outline=[(0,0),(2,0),(2,1.8),(1.8,2),(0,2)]
positions=[0,.25,.75,1]
points=[(x,y,z) for z in positions for x,y in outline]
quads=[(i+5*j,(i+1)%5+5*j,(i+1)%5+5*j+5,i+5*j+5) for j in range(3) for i in range(5)]
mesh.from_pydata(points,[],quads+[tuple(reversed(range(5))),tuple(range(15,20))])
rail=bpy.data.objects.new('RailTest',mesh)
ctx.collection.objects.link(rail)
result=run('variable_fillet',target=rail.name,faces=[2,7,12],start_vertex=2,start_radius=.2,end_radius=0)
assert all(abs(x-y)<1e-5 for x,y in zip(result['radii'],[.2,.16875,.03125,0]))
assert sum(len(f.vertices)==3 for f in rail.data.polygons)==6
for z,r in zip(positions,result['radii']):
    points=[v.co for v in rail.data.vertices if abs(v.co.z-z)<1e-5 and v.co.x>1 and v.co.y>1]
    assert len(points)==(7 if r else 1)
    assert all(abs(math.hypot(p.x-2+r,p.y-2+r)-r)<1e-5 for p in points)
from MRelay.automation.extra_mesh_modal import PunchSession
from types import SimpleNamespace
bpy.ops.object.select_all(action='DESELECT')
o.select_set(True)
ctx.view_layer.objects.active=o
for f in o.data.polygons:
    f.select=f.normal.z>.9
old=o.data
session=PunchSession(ctx,1,.25)
o.location.x=2
assert session.handle(ctx,SimpleNamespace(type='LEFTMOUSE',value='PRESS'))=={'CANCELLED'}
assert not o.modifiers and o.data==old and session.tool is None
mat=bpy.data.materials.new('Paint')
mat.use_nodes=True
nodes=mat.node_tree.nodes
shader=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
shader.inputs['Roughness'].default_value=.35
tex=nodes.new('ShaderNodeTexImage')
image=bpy.data.images.new('Sample',2,2,alpha=True,float_buffer=True)
image.pixels[:]=[.2,.4,.8,1.]*4
image.update()
tex.image=image
mat.node_tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
nt=nodes.new('ShaderNodeTexImage')
nt.image=bpy.data.images.new('Normal',1,1,alpha=True,float_buffer=True)
nt.image.colorspace_settings.name='Non-Color'
nt.image.pixels[:]=[.5,.5,1.,1.]
nt.image.update()
nn=nodes.new('ShaderNodeNormalMap')
mat.node_tree.links.new(nt.outputs['Color'],nn.inputs['Color'])
mat.node_tree.links.new(nn.outputs['Normal'],shader.inputs['Normal'])
o.data.materials.clear()
o.data.materials.append(mat)
o.data.materials.append(bpy.data.materials.new('Other'))
o.data.polygons[2].material_index=1
for f in o.data.polygons:f.use_smooth=True
o.data.edges[1].use_edge_sharp=True
o.data.normals_split_custom_set([tuple(f.normal) for f in o.data.polygons for i in f.loop_indices])
o.data.update()
run('save_plug',source=o.name,name='Painted')
payload=json.loads(json.dumps(run('pack_plugs',names=['Painted','Cap'])['payload']))
def counts():
    return tuple(len(k) for k in [bpy.data.meshes,bpy.data.materials,bpy.data.images,bpy.data.objects])
before=counts()
bad=copy.deepcopy(payload)
bad['parts'][1]['polygons'][0][0]=-1
try:run('unpack_plugs',payload=bad,prefix='Bad')
except ValueError:pass
else:raise AssertionError()
assert counts()==before,(counts(),before)
run('unpack_plugs',payload=payload,prefix='Restored')
restored=ctx.scene[xm._plug_key('RestoredPainted')]
assert restored.has_custom_normals and restored.polygons[2].material_index==1
assert all(a.vector.dot(b.vector)>.9999 for a,b in zip(o.data.corner_normals,restored.corner_normals))
rest_shader=next(n for n in restored.materials[0].node_tree.nodes if n.type=='BSDF_PRINCIPLED')
assert abs(rest_shader.inputs['Roughness'].default_value-.35)<1e-6
img=rest_shader.inputs['Base Color'].links[0].from_node.image
assert img!=image and img.packed_file and all(abs(a-b)<1e-5 for a,b in zip(img.pixels,image.pixels))
assert rest_shader.inputs['Normal'].links[0].from_node.type=='NORMAL_MAP'
print('ASSET ROUNDTRIP PASS')

MRelay.unregister()
print('MESH DELTA PASS')
