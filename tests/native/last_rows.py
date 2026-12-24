"""Only run in a separate factory Blender."""
from pathlib import Path
import sys,bpy,tempfile,math,json
from mathutils import Vector,Matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
from MRelay.automation.workspace_ops import viewport
assert bpy.app.background
MRelay.register()
ctx=bpy.context
def run(tool,**args):
    r=mp.step(ctx,tool,**args)
    assert r['passed'],(tool,r)
    return r['operation']
def cube(at=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(location=at)
    return ctx.object
def points(o):
    ctx.view_layer.update()
    return [o.matrix_world@v.co for v in o.data.vertices]
def diff(a,b):
    return max((p-q).length for p,q in zip(a,b))
def record(*rows):
    print('ROWS',*rows,flush=True)
a=cube((1,2,3))
b=cube((2,0,5))
b.parent=a
p=points(a),points(b)
ctx.scene.cursor.location=(.2,.7,.8)
for mode in ('cursor','object','bottom'):
    run('move_origin',names=[a.name],mode=mode,source='Cube')
    assert diff(points(a),p[0])<1e-5 and diff(points(b),p[1])<1e-5
    if mode=='bottom':assert abs(a.location.z-2)<1e-5
record(151,152,153)
a.rotation_euler=(.25,.6,-.8)
a.scale=(.5,1.1,2)
p=points(a),points(b)
original=a.data
run('export_axes',names=[a.name])
assert len(a.data.polygons)==12 and diff(points(a),p[0])<1e-5 and diff(points(b),p[1])<1e-5
run('export_axes',action='restore')
assert a.data==original and diff(points(b),p[1])<1e-5
record(155,173)
font=next((Path(__file__).resolve().parents[2]/'src/mrelay/infheart/native').rglob('*.ttf'))
assert run('prepare_font',path=str(font))['packed']
record(154)
x,y=cube((2,5,6)),cube((2,8,6))
root=run('group',names=[x.name,y.name])['root']
g=bpy.data.objects[root]
run('group_handles',target=root,lock_axes='Z')
assert g['_mr_locks']=='Z'
run('group_transform',target=root,mode='rotate',axis='X',amount=90)
assert abs((x.matrix_world.translation-y.matrix_world.translation).z+3)<1e-5
run('group_transform',target=root,mode='scale',axis='Y',amount=2)
run('group_transform',target=root,mode='translate',amount=1)
assert abs((x.matrix_world.translation-y.matrix_world.translation).length-6)<1e-5
record(197,232)
run('pose_batch',names=[root],label='a')
run('pose_batch',names=[root],label='b')
run('group_transform',target=root,amount=5)
run('pose_batch',names=[root],label='a',action='update')
run('pose_batch',names=[root],label='b',action='restore')
assert abs(g.location.x-3)<1e-5
assert run('pose_batch',names=[root],label='b',action='sort')['groups'][root]==['b','a']
assert run('pose_batch',names=[root],label='b',action='remove')['groups'][root]==['a']
assert len(run('select_groups',names=[root])['selected'])==3
assert len(run('select_groups',names=[x.name],up=True)['selected'])==3
assert len(run('select_set',mode='hierarchy',target=root)['names'])==3
record(165,174,184,185,186,193,206,237)
run('ungroup',target=root)
assert x.parent is None and y.parent is None
record(234)
c=cube()
d=cube((5,5,5))
run('motion_range',target=d.name,source=c.name,start=(0,1),end=(2,8))
c.location.x=3
ctx.view_layer.update()
assert abs(d.location.x-8)<1e-5,d.location
run('motion_range',target=d.name,action='reverse')
assert abs(d.location.x-1)<1e-5,d.location
run('motion_range',target=d.name,action='edit',start=(5,7),end=(1,3))
assert abs(d.location.x-5)<1e-5,d.location
record(192,201,210)
e=cube()
p=e.matrix_world.translation.copy()
run('edge_transform',target=e.name,edge=0,amount=2)
assert abs((e.location-p).length-2)<1e-5
run('edge_transform',target=e.name,edge=0,mode='rotate',axis='NORMAL',amount=45)
run('edge_transform',target=e.name,edge=0,vertices=[0,1],amount=.05)
record(231)
for domain in ('VERT','EDGE','FACE'):
    f=cube()
    ids=[0,2] if domain=='VERT' else [0]
    if domain=='VERT':ids=[f.data.polygons[0].vertices[j] for j in (0,2)]
    before=(len(f.data.vertices),len(f.data.polygons))
    run('smart_geometry',target=f.name,domain=domain,indices=ids)
    assert before!=(len(f.data.vertices),len(f.data.polygons))
record(202,203,204)
f=cube()
run('auto_slide',target=f.name)
assert len(f.modifiers)==1
run('auto_slide',target=f.name,action='cancel')
assert not f.modifiers
run('auto_slide',target=f.name)
run('auto_slide',target=f.name,action='finish')
assert len(f.data.vertices)==8 and not f.modifiers
run('modifier',target=f.name,action='mirror')
run('modifier',target=f.name,action='unmirror')
assert not f.modifiers
record(209,235)
area,s=viewport(ctx)
run('viewport_preset',action='snap',elements=['VERTEX','EDGE'],align=True)
assert ctx.scene.tool_settings.snap_elements=={'VERTEX','EDGE'}
run('viewport_preset',action='transform',orientation='LOCAL',pivot='CURSOR')
assert ctx.scene.tool_settings.transform_pivot_point=='CURSOR'
record(194,196)
for feature in ['orbit','orbit_selection','grid','curvature','annotation','wire','outline','cavity','groups','projection']:
    for j in range(2):run('viewport_toggle',feature=feature)
run('view',action='reset')
for view in ('TOP','BOTTOM','LEFT','RIGHT','FRONT','BACK'):run('view',action='axis',value=view)
assert s.region_3d.view_perspective=='ORTHO'
run('view',action='light_angle',value=.7)
assert abs(s.shading.studiolight_rotate_z-.7)<.001
run('view',action='shading',value='WIREFRAME')
assert s.shading.type=='WIREFRAME'
record(171,175,211,213,217,218,219,220,221,222,224,229,230,240)
run('smart_camera',action='fit',names=[f.name])
from bpy_extras.object_utils import world_to_camera_view
for point in points(f):
    v=world_to_camera_view(ctx.scene,ctx.scene.camera,point)
    assert 0<v.x<1 and 0<v.y<1
run('smart_camera')
assert s.region_3d.view_perspective=='PERSP'
run('camera_control',mode='focus',target=f.name)
run('camera_control',mode='select_focus')
assert ctx.scene.camera.data.dof.focus_object.select_get()
run('camera_control',mode='projection')
assert ctx.scene.camera.data.type=='ORTHO'
record(205,183,216)
col=bpy.data.collections.new('AssemblySample')
ctx.scene.collection.children.link(col)
col.objects.link(f)
run('asset',label=col.name,action='mark')
assert col.asset_data
instance=bpy.data.objects[run('asset',label=col.name,action='instance')['instance']]
ctx.view_layer.update()
start=instance.location.copy()
run('assembly_origin',label=col.name,location=(2,3,4))
assert (instance.location-start-Vector((2,3,4))).length<1e-5
run('assembly_origin',label=col.name,action='reset')
assert (instance.location-start).length<1e-5
assert f.name in run('select_set',mode='collection',target=col.name)['names']
record(169,182,189,233)
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    asset=str(base/'source.blend')
    run('library_asset',collection=col.name,path=asset)
    run('asset_import',label=col.name,path=asset,method='LINK')
    assert run('library_refresh',mode='all')['count']==1
    linked=next(c for c in bpy.data.collections if c.library)
    inst=bpy.data.objects.new('LocalLink',None)
    inst.instance_type='COLLECTION'
    inst.instance_collection=linked
    ctx.collection.objects.link(inst)
    assert run('library_refresh',mode='active',names=[inst.name])['count']==1
    record(160,161,190)
    run('hierarchy',target=f.name,action='remove_collection',other=col.name)
    assert f.name not in col.objects
    run('asset',label=col.name,action='unmark')
    assert not col.asset_data
    record(162,163)
    run('save_document',action='save_as',path=str(base/'a009.blend'))
    assert Path(bpy.data.filepath).name=='a009.blend'
    run('save_document',action='save')
    (base/'a010.blend').write_bytes(b'keep')
    run('save_document',action='increment')
    assert Path(bpy.data.filepath).name=='a011.blend' and (base/'a010.blend').read_bytes()==b'keep'
    record(176,177,178)
MRelay.unregister()
print('LAST PASS')
