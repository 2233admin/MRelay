from pathlib import Path
import sys,bpy,math
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']

bpy.ops.mesh.primitive_cylinder_add(vertices=12)
obj=ctx.object
edges=[e.index for e in obj.data.edges if abs(obj.data.vertices[e.vertices[0]].co.z-obj.data.vertices[e.vertices[1]].co.z)<.01]
for mode in ['space','relax','circle']:
    op=run('loop_edit',target=obj.name,edges=edges[::-1],mode=mode,cubic=True,radius=1.25,iterations=2)
    assert op['chains']==2
assert all(abs(v.co.xy.length-1.25)<1e-5 for v in obj.data.vertices)
a=ctx.view_layer.objects['Cube']
a.location=(3,2,1)
root=run('group',names=[obj.name,a.name])['root']
old=a.matrix_world.copy()
ctx.scene.cursor.rotation_euler.z=.75
run('group_frame',target=root,location='WORLD',rotation='CURSOR')
assert max(abs(x-y) for l,r in zip(old,a.matrix_world) for x,y in zip(l,r))<1e-5
assert len(run('select_groups',names=[a.name],up=True)['selected'])==3
bpy.ops.mesh.primitive_cube_add(location=(4,1,1))
b=ctx.object
r2=run('group',names=[b.name])['root']
names=[root,r2]
run('pose_batch',names=names,label='A')
run('pose_batch',names=names,label='B')
res=run('pose_batch',names=names,label='B',action='sort')
assert res['groups'][root]==['B','A']
a.location.x+=2
run('pose_batch',names=names,label='A',action='restore')
assert abs(a.location.x-3)<1e-5
run('pose_batch',names=[r2],label='A',action='remove')
a.location.x+=3
try:run('pose_batch',names=names,label='A',action='restore')
except KeyError:pass
else:raise AssertionError
assert abs(a.location.x-6)<1e-5
src=bpy.data.collections.new('fixture')
for o in [a,ctx.view_layer.objects[root]]:src.objects.link(o)
child=bpy.data.collections.new('child')
src.children.link(child)
child.objects.link(a)
for linked in (False,True):
    name='variant'+str(linked)
    result=run('assembly_variant',label=src.name,name=name,linked=linked,tags=['fixture'],origin=(1,2,3))
    copy=bpy.data.objects[result['objects'][a.name]]
    assert (copy.data==a.data)==linked and copy.parent.name==result['objects'][root]
    assert bpy.data.collections[name].children[0].objects[0]==copy
    assert bpy.data.collections[name].asset_data.tags[0].name=='fixture'
print('WORKFLOW PASS')
