"""Compare independent procedural fixtures against measured outputs. Run only in factory background."""
import json,sys,bpy,hashlib
from pathlib import Path
assert bpy.app.background
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'tools'))
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
expected=json.loads((root/'reference_metrics.json').read_text())
def record(label,op):
    actual=op()
    if 'positions' in actual:
        actual['vertices_sha256']=hashlib.sha256(json.dumps([[x+0.0 for x in v] for v in actual.pop('positions')],separators=(',',':')).encode()).hexdigest()
    assert json.loads(json.dumps(actual))==expected[label],(label,actual)
    print('MATCH',label)

def reset():
    if ctx.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add()
    return ctx.object
def stats(o):
    if ctx.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    ctx.view_layer.update()
    d=o.data
    return {'V':len(d.vertices),'F':len(d.polygons),'T':len(d.loop_triangles),'smooth':sum(p.use_smooth for p in d.polygons),'uv':len(d.uv_layers),'positions':sorted(tuple(round(x,5) for x in v.co) for v in d.vertices)}

def quad(i):
    reset()
    r=mp.step(ctx,'sphere_subdivision',subdivisions=i,unwrap='NONE',align_rotation=False)
    return stats(bpy.data.objects[r['operation']['object']])
def group():
    a=reset()
    bpy.ops.mesh.primitive_cube_add(location=(3,1,2))
    b=ctx.object
    a.select_set(True)
    mp.step(ctx,'group',names=[a.name,b.name])
    ctx.view_layer.update()
    return {'parented':a.parent==b.parent and a.parent is not None,'center':tuple(a.parent.matrix_world.translation),'child':tuple(b.matrix_world.translation)}
def edge(name):
    o=reset()
    for e in o.data.edges:e.select=False
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_mode(type='EDGE')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    o.data.edges[0].select=True
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.bevel(offset=.25,segments=1 if name in ('fuse','unchamfer') else 4)
    bpy.ops.mesh.select_mode(type='FACE')
    bpy.ops.object.mode_set(mode='OBJECT')
    ids=[p.index for p in o.data.polygons if max(map(abs,p.normal))<.99999]

    args={'cuts':4} if name=='fuse' else {'mode':name}
    r=mp.step(ctx,'fuse' if name=='fuse' else 'band_edit',target=o.name,faces=ids,**args)
    assert r['passed']
    return stats(o)
for i in (1,2,3,4):record('quadsphere.'+str(i),lambda:quad(i))
record('group',group)
for n in ['unbevel','unchamfer','unfuse','fuse']:record(n,lambda:edge(n))

o=reset()
r=mp.step(ctx,'cleanup',target=o.name,faces=[0],side='BOUNDARY',sharp=True,triangulate=True)
assert r['passed'] and r['operation']['marked']==4 and len(o.data.polygons)==7
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
bpy.ops.object.mode_set(mode='OBJECT')
o=reset()
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_mode(type='EDGE')
bpy.ops.mesh.select_all(action='DESELECT')
bpy.ops.object.mode_set(mode='OBJECT')
o.data.edges[0].select=True
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.bevel(offset=.25,segments=4)
bpy.ops.object.mode_set(mode='OBJECT')
def faces():
    return [p.index for p in o.data.polygons if max(map(abs,p.normal))<.99999]
r=mp.step(ctx,'band_edit',mode='refuse',target=o.name,faces=faces(),cuts=4)
assert r['passed'] and len(o.data.vertices)==18
r=mp.step(ctx,'band_edit',mode='unbevel',target=o.name,faces=faces(),sharps=True,bevel_weight=.67,slide=.1)
assert r['passed'] and len(o.data.vertices)==8
assert any(abs(val.value-.67)<1e-5 for val in o.data.attributes['bevel_weight_edge'].data)
