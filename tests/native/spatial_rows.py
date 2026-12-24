from pathlib import Path
import bpy,sys,tempfile,math,bmesh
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
a.rotation_euler=(.1,.2,.5)
a.scale=(2,3,1)
bpy.ops.mesh.primitive_cube_add(location=(2,3,4))
b=ctx.object
run('align_surface',target=b.name,source=a.name,edge=0,position=.5,roll=30)
p,q=(a.matrix_world@a.data.vertices[j].co for j in a.data.edges[0].vertices)
assert (b.location-(p+q)/2).length<1e-5
assert abs(b.matrix_world.col[0].xyz.dot((q-p).normalized())-1)<1e-5
run('align_bounds',names=[a.name,b.name],source=a.name,side='MAX',axis='Y',gap=2)
def peak(o):return max((o.matrix_world@v.co).dot(a.matrix_world.col[1].xyz.normalized()) for v in o.data.vertices)
assert abs(peak(b)-peak(a)-2)<1e-5
print('ROWS 79 81')
run('switch_mode',mode='toggle')
assert ctx.mode=='EDIT_MESH'
run('switch_mode',mode='VERT')
run('switch_mode',mode='EDGE',extend=True)
assert tuple(ctx.tool_settings.mesh_select_mode)[:2]==(True,True)
run('switch_mode',mode='FACE',expand=True)
bpy.ops.mesh.select_all(action='DESELECT')
bm=bmesh.from_edit_mesh(b.data)
bm.faces.ensure_lookup_table()
f=bm.faces[0]
f.select_set(True)
bm.select_history.add(f)
expected=b.matrix_world@f.calc_center_median()
run('cursor_selection',mode='active')
assert (ctx.scene.cursor.location-expected).length<1e-5
run('cursor_selection',mode='origin',orientation='world')
assert ctx.scene.cursor.location.length==0 and ctx.scene.cursor.matrix.to_quaternion().angle<1e-5
run('switch_mode')
assert ctx.mode=='OBJECT'
print('ROWS 110 111 122 144')
bpy.ops.mesh.primitive_cube_add()
m=ctx.object
bm=bmesh.new()
bm.from_mesh(m.data)
bm.verts.new((3,3,3))
bm.to_mesh(m.data)
bm.free()
run('cleanup_mesh',target=m.name)
assert len(m.data.vertices)==8
print('ROWS 96')
with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'light.png'
    img=bpy.data.images.new('test world',width=8,height=4)
    img.filepath_raw=str(path)
    img.file_format='PNG'
    img.save()
    r=run('world_texture',path=str(path),strength=2.,angle=45,pack=True)
    assert ctx.scene.world.name==r['world'] and bpy.data.images[r['image']].packed_file
    mapping=next(n for n in ctx.scene.world.node_tree.nodes if n.type=='MAPPING')
    assert abs(mapping.inputs['Rotation'].default_value.z-math.pi/4)<1e-6
print('ROWS 77')
