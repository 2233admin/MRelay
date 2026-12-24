import sys,tempfile,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def call(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
o=ctx.object
n=o.name
call('diagnostics',debug=True)
call('scene_label',target=n,text='Test')
call('smooth_angle',target=n)
call('align_points',target=n,indices=[0,1],uv=True)
ids=list(o.data.edges[0].vertices)
call('slide_vertex',target=n,vertex=ids[0],neighbor=ids[1],factor=.12)
call('stash',target=n,action='save',name='Test')
call('snapshot_sweep',target=n,names=['Test'])
call('save_plug',source=n,name='Plug')
call('plug_props',name='Plug',properties={'category':'Example'})
call('assembly',names=[n],label='Part',instance=False)
call('assembly_edit',label='Part')
call('assembly_edit',label='Part',action='finish')
call('bevel_shader',target=n)
nodes=o.active_material.node_tree.nodes
v=nodes.new('ShaderNodeValue')
a=nodes.new('ShaderNodeMath')
o.active_material.node_tree.links.new(v.outputs[0],a.inputs[0])
clones=call('duplicate_nodes',target=n,nodes=[v.name,a.name])['nodes']
assert nodes[clones[1]].inputs[0].is_linked
bpy.ops.mesh.primitive_cube_add(location=(4,0,0))
b=ctx.object
call('link_motion',target=b.name,source=n)
call('driver_range',target=b.name,reverse=True)
with tempfile.TemporaryDirectory() as folder:
    path=str(Path(folder)/'Asset.blend')
    call('bookmarks',label='asset',directory=folder)
    call('library_asset',collection='Part',path=path)
    assert 'Part' in call('project_browser',directory=folder)['collections']
    call('asset_import',path=path,label='Part')
assert hasattr(bpy.types,'MR_MT_tools')
MRelay.unregister()
print('LOCAL PASS',len(mp.catalog()))
