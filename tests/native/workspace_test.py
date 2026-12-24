from pathlib import Path
import bpy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def call(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
bpy.ops.mesh.primitive_cube_add(location=(3,0,0))
b=ctx.object
for action,value in [('grid',False),('wire',True),('outline',False),('annotation',False),('cavity',True),('sidebar',False),('toolbar',False),('curvature',None),('shading','SOLID'),('matcap',None),('light_angle',0),('clip',(.01,500)),('projection',None),('axis','FRONT'),('focus',None),('reset',None)]:
    print(action)
    call('view',action=action,value=value,names=[b.name])
for action,value in [('snap',['VERTEX']),('orientation','LOCAL'),('pivot','CURSOR'),('resolution',[600,400]),('eevee',16)]:
    call('scene_preset',action=action,value=value)
call('world',density=.01)
call('bevel_shader',target=b.name)
call('material_pick',target=a.name,source=b.name)
assert a.active_material==b.active_material
call('modifier',target=b.name,action='mirror')
call('modifier',target=b.name,action='unmirror')
call('modifier',target=b.name,action='slide',source=a.name)
call('modifier',target=b.name,action='finish_slide')
call('hierarchy',target=a.name,action='add',other=b.name)
call('hierarchy',target=b.name,action='detach')
call('hierarchy',target=b.name,action='unique')
call('collection',names=[a.name,b.name],label='Kit')
call('hierarchy',target=b.name,action='remove_collection',other='Kit')
for action,value in [('mark',None),('variant','Test'),('origin',[0,0,1]),('unmark',None)]:
    call('asset',label='Kit',action=action,value=value)
inst=call('asset',label='Test',action='instance')['instance']
assert call('assembly_parts',target=inst)['objects']
a.scale=(2,1,1)
call('apply_static',target=a.name)
assert a.scale.x==1 and a.dimensions.x==4
clone=call('game_copy',names=[a.name])['objects'][0]
assert len(bpy.data.objects[clone].data.polygons)==12
call('game_visibility',label='Game',visible=False)
assert bpy.data.collections['Game'].hide_render
import tempfile
ctx.scene.render.engine='CYCLES'
ctx.scene.cycles.samples=1
ctx.scene.cycles.use_denoising=False
ctx.scene.camera.data.dof.use_dof=False
call('scene_preset',action='resolution',value=(64,64))
with tempfile.TemporaryDirectory() as folder:
    dst=Path(folder)/'check.png'
    call('render_copy',path=str(dst))
    assert dst.read_bytes().startswith(bytes([137,80,78,71]))
    try:call('render_copy',path=str(dst))
    except ValueError:pass
    else:raise AssertionError()
assert call('boundary_curve',target=a.name,faces=[0,1])['loops']>=1
r=call('ink_import',strokes=[[(.1,.1,.4),(.2,.2,.4),(.3,.3,.4)]])
assert r['samples']==2
strip=call('trim_strip',points=[(0,0,0),(1,0,0),(1,2,0)])
assert bpy.data.objects[strip['object']].data.uv_layers.active
bpy.ops.mesh.primitive_cube_add()
x=ctx.object
call('save_plug',source=x.name,name='Insert')
for action in ['add','assign','move','reload','detach','remove']:
    call('plug_library',action=action,label='A',names=['Insert'])
call('smart_edit',target=x.name,mode='triangulate',indices=[0])
assert len(x.data.polygons)==7
call('stash_index',target=x.name,mode='swap')
assert len(x.data.polygons)==6
ids=list(x.data.polygons[0].vertices)
call('smart_edit',target=x.name,mode='connect',indices=[ids[0],ids[2]])
tri=[p.index for p in x.data.polygons if len(p.vertices)==3]
call('smart_edit',target=x.name,mode='quads',indices=tri)
call('view_mode',mode='FACE')
call('view_mode',mode='OBJECT')
assert len(x.data.polygons)==6
bl=bpy.ops.mesh.primitive_cube_add()
x=ctx.object
endpoints=list(x.data.edges[0].vertices)
call('smart_edit',target=x.name,mode='subdivide',indices=[0])
assert len(x.data.vertices)==9
v=next(v for v in x.data.vertices if min(abs(c) for c in v.co)<.1)
v.co=v.co.lerp(x.data.vertices[endpoints[0]].co,.4)
call('edge_space',target=x.name,vertices=[endpoints[0],v.index,endpoints[1]])
assert any(min(abs(c) for c in v.co)<1e-5 for v in x.data.vertices)
bpy.ops.mesh.primitive_cube_add()
testbox=ctx.object
call('convert_selection',target=testbox.name,mode='faces')
r=call('group',names=[testbox.name])
base=testbox.matrix_world.copy()
call('group_move_origin',target=r['root'],point=[1,2,3])
assert (testbox.matrix_world.translation-base.translation).length<.001
ctx.scene.world.node_tree.nodes.new('ShaderNodeTexEnvironment')
call('world_rotate',angle=.8)
with tempfile.TemporaryDirectory() as tmp:
    asset_file=Path(tmp)/'Assets.blend'
    call('library_asset',collection='Test',path=str(asset_file))
    with bpy.data.libraries.load(str(asset_file)) as (source,dest):
        assert 'Test' in source.collections
    current=bpy.data.filepath
    new=call('project_copy',directory=tmp)['path']
    assert Path(new).is_file() and current==bpy.data.filepath
MRelay.unregister()
print('WORKSPACE PASS')
