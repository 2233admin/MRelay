import bpy,tempfile,sys
from pathlib import Path
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
from MRelay.automation.workspace_ops import viewport
assert bpy.app.background
MRelay.register()
ctx=bpy.context
def run(tool,**args):
    result=mp.step(ctx,tool,**args)
    assert result['passed'],result
    return result['operation']
a=ctx.object
bpy.ops.mesh.primitive_cube_add(location=(2,3,4))
b=ctx.object
run('organize_collection',names=[a.name],label='A',move=True)
run('organize_collection',names=[b.name],label='A',merge=True)
assert len(a.users_collection)==1 and len(b.users_collection)==2
print('ROWS 107')
mod=b.constraints.new('COPY_LOCATION')
mod.target=a
r=run('assembly_variant',label='A',name='Variant',linked=False)
cp=bpy.data.objects[r['objects'][b.name]]
assert cp.constraints[0].target==bpy.data.objects[r['objects'][a.name]]
print('ROWS 106')
b.constraints.remove(mod)
inner=bpy.data.collections.new('Nest')
node=bpy.data.objects.new('Nested',None)
node.instance_type='COLLECTION'
node.instance_collection=bpy.data.collections['A']
node.instance_collection.instance_offset=(1,0,0)
node.location=(4,0,0)
inner.objects.link(node)
ctx.scene.collection.children.link(inner)
root=bpy.data.objects.new('Assembly',None)
ctx.scene.collection.objects.link(root)
root.instance_type='COLLECTION'
root.instance_collection=inner
root.location=(1,1,1)
ctx.view_layer.update()
result=run('expand_instance',target=root.name,linked=True)
assert len(result['objects'])==2
clone=next(bpy.data.objects[n] for n in result['objects'] if bpy.data.objects[n].data==a.data)
assert (clone.location-Vector((4,1,1))).length<1e-5,clone.location
print('ROWS 113')
s=viewport(ctx)[1]
s.overlay.show_cursor=False
s.lens=28
run('view_profile',label='Draft')
s.overlay.show_cursor=True
s.lens=50
run('view_profile',label='Draft',action='apply')
assert not s.overlay.show_cursor and abs(s.lens-28)<.001
print('ROWS 112')
with tempfile.TemporaryDirectory() as tmp:
    run('backup',action='start',directory=tmp,copies=2,seconds=60)
    assert run('backup',action='now')['remaining']==1
    assert not run('backup',action='now')['active']
    assert len(list(Path(tmp).glob('*.blend')))==2
    run('backup',action='stop')
    run('versioned_startup',directory=tmp)
    run('versioned_startup',directory=tmp)
    assert (Path(tmp)/'startup_0002.blend').is_file()
assert Path(run('open_folder',mode='temp')['path']).is_dir()
print('ROWS 90 150 179')
assert bpy.ops.mrelay.dummy(desc='Example')=={'CANCELLED'}
run('keymap',action='set',items=[dict(id='mrelay.ink_capture',key='F8',ctrl=True)])
assert len(run('keymap',action='reset')['items'])==4
assert run('keymap',action='restore')['items'][0]['key']=='F8'
print('ROWS 118 170 172')
MRelay.unregister()
