# SPDX-License-Identifier: GPL-3.0-only
import sys,math,bpy,bmesh
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def run(tool,**kw):
    result=mp.step(ctx,tool,**kw)
    assert result['passed'],str(result)[:400]
    return result['operation']
def volume(obj):
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    assert all(e.is_manifold for e in bm.edges)
    val=bm.calc_volume(signed=True)
    bm.free()
    return val
def bore():
    mesh=bpy.data.meshes.new('Bore')
    verts=[]
    faces=[]
    n=16
    for r,z in [(2,-1),(2,1),(1,1),(1,-1)]:
        verts.extend([(r*math.cos(i*math.tau/n),r*math.sin(i*math.tau/n),z) for i in range(n)])
    for k in range(4):
        a,b=k*n,((k+1)%4)*n
        for i in range(n):
            j=(i+1)%n
            faces.append([a+i,a+j,b+j,b+i])
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    obj=bpy.data.objects.new('Bore',mesh)
    ctx.collection.objects.link(obj)
    obj.rotation_euler=(.3,.4,.5)
    return obj
cube=ctx.object
for left in (True,False):
    obj=bore()
    base=volume(obj)
    old=[tuple(v.co) for v in obj.data.vertices]
    op=run('thread_wall',target=obj.name,faces=list(range(32,48)),pitch=.5,depth=.1,left=left)
    assert op['turns']==4 and op['added']==16*47
    assert all(tuple(v.co)==old[v.index] for v in list(obj.data.vertices)[:64])
    assert volume(obj)>base
    data=[round(v.co.xy.length,4) for v in obj.data.vertices]
    if left:first=data
    else:assert first!=data
print('THREAD PASS')
bpy.ops.mesh.primitive_cube_add()
mirror=ctx.object
op=run('mirror_axes',target=mirror.name,axes='XY',bisect='XY',flip='Y',uv='UV',uv_offset=(1.,2.),clip=True,merge=True)
mod=mirror.modifiers[op['modifier']]
assert mod.use_clip and mod.use_mirror_merge and mod.use_mirror_u and mod.use_mirror_v
evaluated=mirror.evaluated_get(ctx.evaluated_depsgraph_get())
assert abs(volume(evaluated)-8)<.0001
assert max(l.uv.y for l in evaluated.data.uv_layers.active.data)>2
print('MIRROR PASS')
bpy.ops.mesh.primitive_plane_add(size=6,rotation=(.34,.27,.18))
tool=ctx.object
for o in [cube,tool]:o.select_set(True)
prev=set(ctx.selected_objects)
op=run('mesh_intersection',target=cube.name,source=tool.name,seam=True,sharp=True)
assert abs(volume(cube)-8)<1e-4
assert len(op['edges'])==4 and len(cube.data.polygons)==10
assert all(cube.data.edges[e].use_seam and cube.data.edges[e].use_edge_sharp for e in op['edges'])
assert ctx.object==tool and set(ctx.selected_objects)==prev
assert len(tool.data.polygons)==1
bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=.5,depth=5,rotation=(.1,.08,.17))
tool=ctx.object
op=run('mesh_intersection',target=cube.name,source=tool.name,seam=True)
assert len(op['edges'])>=24 and abs(volume(cube)-8)<1e-4
tool.location.z=20
base=cube.data
try:run('mesh_intersection',target=cube.name,source=tool.name)
except ValueError:pass
else:raise AssertionError('Missing intersection accepted')
assert cube.data==base and ctx.object==tool
assert not any(o.name.startswith('MRelay intersection trial') for o in bpy.data.objects)
MRelay.unregister()
print('DETAIL ROWS PASS')
