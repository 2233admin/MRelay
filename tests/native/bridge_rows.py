import sys,bpy,bmesh,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp,mesh_trial
assert bpy.app.background
ctx=bpy.context
base=ctx.object
def run(tool,**kw):
    result=mp.step(ctx,tool,**kw)
    assert result['passed'],result
    return result['operation']
face=max(base.data.polygons,key=lambda p:p.normal.z).index
for count in [4,8]:
    bpy.ops.mesh.primitive_cylinder_add(vertices=count,radius=1,depth=2,location=(5,0,0))
    insert=ctx.object
    run('save_plug',name=insert.name,source=insert.name)
    cap=min(insert.data.polygons,key=lambda p:p.normal.z).index
    result=run('conform_plug',target=base.name,name=insert.name,face=face,mode='BRIDGE',scale=.4,sink=-.4,cap=cap)
    bm=bmesh.new()
    bm.from_mesh(base.data)
    assert all(e.is_contiguous for e in bm.edges)
    expected=8+count*.4**2*math.sin(2*math.pi/count)*.4
    assert abs(bm.calc_volume()-expected)<1e-5,(bm.calc_volume(),expected)
    bm.free()
    mesh_trial.swap(base)
    assert len(base.data.polygons)==6
print('ROWS 45')
