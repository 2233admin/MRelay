import sys,bpy,math
from pathlib import Path
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
run('stash',target=a.name,name='base',action='save')
a.shape_key_add(name='Basis')
k=a.shape_key_add(name='wide')
k.data[1].co.x+=.5
bpy.ops.mesh.primitive_cube_add(location=(3,4,5))
b=ctx.object
b.parent=a
a.rotation_euler.z=.4
a.scale=(2,.3,1.1)
ctx.view_layer.update()
pos=a.matrix_world@k.data[1].co
child=b.matrix_world.translation.copy()
run('bake_local',target=a.name)
assert (a.matrix_world@a.data.shape_keys.key_blocks['wide'].data[1].co-pos).length<1e-5
assert (b.matrix_world.translation-child).length<1e-5 and (a.scale-Vector((1,1,1))).length<1e-5
assert (a['_mr_saved_mesh_base'].vertices[0].co-a.data.vertices[0].co).length<1e-5
print('ROWS 87')
old=ctx.scene.camera
bpy.ops.object.camera_add()
new=ctx.object
assert run('cycle_camera',action='active',target=new.name,all_views=True)['views']>0
assert run('cycle_camera',action='previous')['camera']==old.name
assert run('cycle_camera',action='next')['camera']==new.name
print('ROWS 139 147')
run('clean_document',action='unlink',names=[new.name])
assert not new.users_collection and ctx.scene.camera is None
print('ROWS 94')
