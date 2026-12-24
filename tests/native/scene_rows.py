from pathlib import Path
import sys,bpy,tempfile,math
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
from MRelay.automation.workspace_ops import viewport
assert bpy.app.background
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
def mark(*rows):print('ROWS',*rows,flush=True)
s=viewport(ctx)[1]
initial=s.clip_end
run('fit_clipping',names=['Cube'])
assert s.clip_end!=initial
run('fit_clipping',action='restore')
assert s.clip_end==initial
mark(97)
run('isolate_level',names=['Cube'])
assert ctx.scene.camera.hide_get()
run('isolate_level',action='pop')
assert not ctx.scene.camera.hide_get()
mark(129)
run('shade_toggle',target='Cube',angle=30)
assert all(e.use_edge_sharp for e in a.data.edges)
run('shade_toggle',target='Cube',angle=30)
assert not any(e.use_edge_sharp for e in a.data.edges)
for flag in [True,False]:
    run('shade_toggle',target='Cube')
    assert all(p.use_smooth==flag for p in a.data.polygons)
mark(199,215,227)
assert 'Cube' in run('select_set',mode='center')['names']
a.display_type='WIRE'
assert 'Cube' in run('select_set',mode='wire')['names']
a.display_type='SOLID'
ctx.scene.cursor.location=(.4,.3,.2)
run('cursor',mode='move',names=['Cube'])
assert (a.location-ctx.scene.cursor.location).length<.00001
mark(181,187,188)
run('world',density=.01)
assert any(n.type=='PRINCIPLED_VOLUME' for n in ctx.scene.world.node_tree.nodes)
mark(198)
bpy.ops.object.grease_pencil_add(type='EMPTY')
gp=ctx.object
layer=gp.data.layers.new('draw',set_active=True)
drawing=layer.frames.new(ctx.scene.frame_current).drawing
drawing.add_strokes([3])
for v,p in zip(drawing.strokes[0].points,[(0,0,3),(1,0,3),(1,1,3)]):v.position=p
r=run('grease_project',target=gp.name,source='Cube',offset=.01)
assert r['points']==3 and r['object']!=gp.name
mark(200)
c=bpy.data.collections.new('Unused branch')
ctx.scene.collection.children.link(c)
sub=bpy.data.collections.new('Unused leaf')
c.children.link(sub)
run('cleanup_scene',mode='collections',apply=[c.name,sub.name])
assert not bpy.data.collections.get('Unused branch')
unused=bpy.data.meshes.new('Orphan')
run('cleanup_scene',mode='unused',apply=['Mesh/Orphan'])
assert not bpy.data.meshes.get('Orphan')
mark(157,158)
bpy.ops.mesh.primitive_cube_add()
dummy=ctx.object
dummy.name='Unlinked fixture'
candidate=run('cleanup_scene',mode='non_assets')['eligible']
assert dummy.name in candidate,candidate
run('cleanup_scene',mode='non_assets',apply=[dummy.name])
assert not dummy.users_collection
mark(95)
run('shortcuts',enabled=True)
assert len(run('keymap')['items'])==4
run('shortcuts',enabled=False)
assert len(run('keymap')['items'])==0
mark(226)
print('SCENE PASS')
