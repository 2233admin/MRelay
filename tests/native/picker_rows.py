import sys,tempfile
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import picker_ops as p, art_ops
from MRelay.automation.modeling_plan import step
ctx = bpy.context
art_ops.register()
assert p.TOOLS.items()<=art_ops.TOOLS.items()
assert bpy.ops.mrelay.material_picker.get_rna_type()
a=step(ctx,'dual_matcap')['operation']
b=p.dual_matcap(ctx)['operation']
assert (a['name'],b['name'])==('basic_bright.exr','basic_dark.exr'),(a,b)
assert p.dual_matcap(ctx,restore=True)['operation']['light']=='STUDIO'
print('matcap OK')
m=bpy.data.meshes.new('UV')
m.from_pydata([(i+4,j,0) for i in (0,1,2,4,5) for j in (0,1)],[],[(0,2,3,1),(2,4,5,3),(6,8,9,7)])
obj=bpy.data.objects.new('UV',m)
ctx.scene.collection.objects.link(obj)
layer=m.uv_layers.new()
for loop in m.loops:
    layer.data[loop.index].uv=m.vertices[loop.vertex_index].co.xy
ctx.view_layer.update()
r=step(ctx,'uv_island_align',target=obj.name,faces=[0,2],axis='U',anchor='MIN')
assert r['passed'] and r['operation']['islands']==2,r
assert [x.uv.x for x in obj.data.uv_layers.active.data]==[4,5,5,4,5,6,6,5,4,5,5,4]
r=p.uv_island_align(ctx,obj.name,faces=[1],axis='V',anchor='MAX',value=5)
assert r['passed'] and [x.uv.y for x in obj.data.uv_layers.active.data]==[4,4,5,5]*2+[0,0,1,1]
print('UV OK')
cube=ctx.scene.objects['Cube']
mat=bpy.data.materials.new('Ocean')
cube.data.materials.clear()
cube.data.materials.append(mat)
ctx.view_layer.update()
hit,face=p.ray_face(ctx,(0,0,8),(0,0,-1))
assert hit==cube
from types import SimpleNamespace
from unittest.mock import patch
from bpy_extras import view3d_utils as vu
class Modal:
    source_hit = None
    modal = p.MR_OT_material_picker.modal
    area = SimpleNamespace(header_text_set=lambda _:None)
    def finish(self):
        p._active.remove(self)
    def report(self,level,text):
        raise RuntimeError(text)
op=Modal()
p._active.append(op)
event=SimpleNamespace(type='LEFTMOUSE',value='PRESS',mouse_region_x=20,mouse_region_y=30,shift=False)
with patch.object(vu,'region_2d_to_origin_3d',side_effect=[(0,0,8),(5.5,0.5,8)]), patch.object(vu,'region_2d_to_vector_3d',return_value=(0,0,-1)):
    assert op.modal(ctx,event)=={'RUNNING_MODAL'}
    event.shift=True
    assert op.modal(ctx,event)=={'FINISHED'}
assert [x.material_index for x in obj.data.polygons]==[0,1,0]
assert obj.data.materials[0] is None and p.face_material(obj,1)==mat
assert step(ctx,'material_drop',target=obj.name,source=cube.name)['passed']
assert all(x.material_index==1 for x in obj.data.polygons)
print('material OK')
for n in (1,2):
    r=step(ctx,'annotation_stroke',points=[(0,0,0),(1,2,n)],frame=8)
    assert r['operation']['strokes']==n
art_ops.unregister()
with tempfile.TemporaryDirectory() as t:
    f=str(Path(t)/'review.blend')
    bpy.ops.wm.save_as_mainfile(filepath=f)
    bpy.ops.wm.open_mainfile(filepath=f)
    frame=bpy.context.scene.annotation.layers['Review'].frames[0]
    assert frame.frame_number==8 and len(frame.strokes)==2
    assert tuple(frame.strokes[1].points[1].co)==(1,2,2)
print('PICKER_ROWS_OK')
