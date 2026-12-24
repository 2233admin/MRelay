import bpy, tempfile, sys, hashlib, os, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
from MRelay.automation import desktop_ops
MRelay.register()
ctx=bpy.context

def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']

def reject(tool,**kw):
    try:run(tool,**kw)
    except ValueError:return
    raise AssertionError(tool)

assert bpy.ops.mrelay.dummy(desc='example')=={'CANCELLED'}
if ctx.window_manager.keyconfigs.addon:
    run('keymap',action='reset')
    assert not run('keymap',action='restore')['items']
    item=dict(id='mrelay.tool_pie',key='F7',alt=True)
    run('keymap',action='set',items=[item])
    desktop_ops._shortcuts[0][1].active=False
    reject('keymap',action='set',items=[item,item])
    assert len(run('keymap',action='reset')['items'])==4
    row=run('keymap',action='restore')['items'][0]
    assert row['key']=='F7' and row['alt'] and not row['active']
else:
    print('NO KEYCONFIG')
with tempfile.TemporaryDirectory() as tmp:
    run('versioned_startup',directory=tmp)
    assert (Path(tmp)/'startup_0001.blend').is_file()
    if os.getenv('MRELAY_TEST_HOME'):
        root=Path(os.environ['MRELAY_TEST_HOME']).resolve()
        assert root==Path(bpy.utils.user_resource('CONFIG')).resolve() and (root/'isolated-test').is_file()
        home=Path(run('versioned_startup',replace_home=True)['path'])
        digest=hashlib.sha256(home.read_bytes()).digest()
        backup=Path(run('versioned_startup',replace_home=True)['backup'])
        assert digest==hashlib.sha256(backup.read_bytes()).digest()
a=ctx.object
a.rotation_euler.z=math.pi/2
bpy.ops.mesh.primitive_cube_add(location=(1,8,0))
b=ctx.object
b.scale.y=2
names=[b.name,a.name]
fit=run('fit_bounds',names=names,source=a.name,create=True)
assert abs(fit['dimensions'][0]-11)<1e-5
run('space_bounds',names=names,source=a.name,axis='X',gap=1)
assert abs(b.location.y-a.location.y-4)<1e-5
reject('space_bounds',names=names,gap=-1)
reject('cutter_preset',external=True)
for shape in ('BOX','CIRCLE','NGON'):
    run('cutter_preset',shape=shape,mode='MAKE')
    run('cutter_shape',points=[(0,0),(1,0),(0,1)])
reject('cutter_shape',points=[(0,0),(1,1),(1,0),(0,1)])
run('cutter_preset',mode='SLICE')
result=run('cutter_shape',target=a.name,center=list(a.location),size=(1,1,4))
dg=ctx.evaluated_depsgraph_get()
import bmesh
volumes=[]
for n in result['outputs']:
    bm=bmesh.new()
    bm.from_object(bpy.data.objects[n],dg)
    volumes.append(bm.calc_volume())
    bm.free()
assert sorted(round(v,4) for v in volumes)==[2.,6.],volumes
MRelay.unregister()
print('MAINTENANCE PASS')
