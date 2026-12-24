from pathlib import Path
import sys,bpy,math
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import first_tools as f
from MRelay.automation import curve_ops
ctx=bpy.context
def op(name,**kw):
    result=f.TOOLS[name](ctx,**kw)
    assert result['passed']
    print(name,kw.get('action',''),flush=True)
    return result['operation']
box=ctx.object
op('center_mesh',target=box.name,indices=list(range(8)),axes='Z',mode='floor')
assert min(v.co.z for v in box.data.vertices)==0
bpy.ops.object.empty_add()
root=ctx.object
box.parent=root
op('group_members',target=root.name,action='adopt')
bpy.ops.mesh.primitive_cube_add(location=(4,0,0))
other=ctx.object
op('group_members',target=root.name,action='attach',names=[other.name],copy_color=True,mirror=True,realign=True)
assert other.parent==root and abs(other.matrix_world.translation.x-4)<1e-4
op('group_members',target=root.name,action='bake_size')
assert root.empty_display_size>2
for i in range(2):
    box.data.materials.append(bpy.data.materials.new('paint'))
assert len(op('seeded_colors',names=[box.name],by='material',seed=1)['colors'])>=2
for mode in ['group','collection','object']:
    op('seeded_colors',names=[box.name,other.name],by=mode)
a=ctx.scene.view_settings.exposure
op('scene_look',label='Night')
ctx.scene.view_settings.exposure=2
op('scene_look',label='Night',action='apply')
assert ctx.scene.view_settings.exposure==a
assert op('area_report')['areas']
op('cursor_orbit',angle=90,steps=2)
assert abs(ctx.scene.cursor.matrix[0][0]-math.sqrt(.5))<1e-5
coll=op('font_sheet',characters='AABBCC')['collection']
assert len(bpy.data.collections[coll].objects)==3
assert op('assembly_metadata',label=coll,tags=['Font'],author='Test')['tags']==['Font']
op('focus_level',names=[other.name],ignore_mirror=True)
assert not other.modifiers[0].show_viewport
op('focus_level',action='pop')
assert other.modifiers[0].show_viewport
r=op('local_copy',target=box.name,copy_materials=True)
assert bpy.data.objects[r['object']].data!=box.data
import tempfile
with tempfile.TemporaryDirectory() as d:
    path=str(Path(d)/'assets.blend')
    bpy.data.libraries.write(path,{box})
    assert op('browser_path',mode='library',filepath=path)['path']==path
name=curve_ops.curve_start(ctx,points=[(0,0,0),(1,1,0),(2,0,0)])['operation']['object']
curve_ops.curve_batch(ctx,name,'smooth',selection={0:[1]},factor=.5)
assert abs(bpy.data.objects[name].data.splines[0].points[1].co.y-.5)<1e-6
print('FIRST ROWS PASS')
from MRelay.automation import studio_actions as studio,workspace_ops as ws,desktop_ops as desk,local_tools as local
op('seeded_colors',names=[box.name],by='material',seed=100)
studio.colors(ctx,[box.name,other.name],by='source',source=other.name)
assert tuple(box.color)==tuple(other.color)
studio.colors(ctx,[box.name],by='material')
assert tuple(box.color)==tuple(box.active_material.diffuse_color)
bpy.ops.mesh.primitive_cube_add()
solo=ctx.object
studio.frame_align(ctx,solo.name,box.name,[0])
assert (solo.location-box.matrix_world@box.data.vertices[0].co).length<1e-6
local.align_points(ctx,solo.name,[0,1],axis='X',at='CENTER')
assert solo.data.vertices[0].co.x==solo.data.vertices[1].co.x
for mode in ['collapse','expand']:
    desk.editor(ctx,mode)
with tempfile.TemporaryDirectory() as directory:
    a=str(Path(directory)/'A.blend')
    b=str(Path(directory)/'B.blend')
    bpy.data.libraries.write(a,{box})
    bpy.data.libraries.write(b,{box})
    assert local.project_browser(ctx,directory,'next',a)['operation']['path']==b
    assert local.project_browser(ctx,directory,'previous',a)['operation']['path']==b
assert 'eligible' in desk.cleanup_plan(ctx,'non_assets')['operation']
print('FIRST INTERFACE PASS')
# Compare rational path samples against Blender's evaluated geometry.
def path_test():
    from mathutils import Vector
    name=curve_ops.curve_start(ctx,'EvalPath',[(0,0,0),(1,2,0),(2,2,1),(3,0,0),(4,1,0)])['operation']['object']
    obj=bpy.data.objects[name]
    curve_ops.curve_edit(ctx,name,'convert',kind='NURBS')
    sp=obj.data.splines[0]
    sp.order_u=4
    sp.resolution_u=16
    sp.points[2].co.w=2
    for closed,endpoint in [(False,True),(False,False),(True,False),(True,True)]:
        sp.use_cyclic_u,sp.use_endpoint_u=closed,endpoint
        ctx.view_layer.update()
        evaluated=obj.evaluated_get(ctx.evaluated_depsgraph_get())
        mesh=evaluated.to_mesh()
        native=[v.co.copy() for v in mesh.vertices]
        evaluated.to_mesh_clear()
        samples=curve_ops.curve_evaluate(ctx,name,spacing='parameter',segments=len(native)-int(not closed))['operation']['samples']
        error=max((Vector(sample[:3])-v).length for sample,v in zip(samples,native))
        print('NATIVE',closed,endpoint,len(native),error)
        assert error<.0001
    curve_ops.curve_evaluate(ctx,name,segments=24,bake=True)
    assert obj.data.splines[0].type=='POLY' and len(obj.data.splines[0].points)==24
    curve_ops.curve_swap(ctx,name)
    assert obj.data.splines[0].type=='NURBS'
    curve_ops.curve_bezier(ctx,name,'convert')
    sp=obj.data.splines[0]
    q=sp.bezier_points[0]
    q.handle_right_type='FREE'
    q.handle_right=(0,4,0)
    b=sp.bezier_points[1]
    m=(q.co+3*q.handle_right+3*b.handle_left+b.co)/8
    vals=curve_ops.curve_evaluate(ctx,name,segments=10,spacing='parameter')['operation']['samples']
    assert (Vector(vals[1][:3])-m).length<1e-5
    print('FIRST CURVE EVAL PASS')
path_test()
def modal_test():
    from MRelay.automation import curve_modal as cm
    from types import SimpleNamespace as NS
    import types
    cm.register()
    area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
    region=next(r for r in area.regions if r.type=='WINDOW')
    def ev(x=0,y=0,kind='LEFTMOUSE',shift=False,ctrl=False):
        return NS(type=kind,value='PRESS',mouse_region_x=x,mouse_region_y=y,shift=shift,ctrl=ctrl)
    def begin(cls):
        op=NS()
        for key in ['invoke','modal','cancel','hint']:
            setattr(op,key,types.MethodType(getattr(cls,key),op))
        assert op.invoke(fake,ev())=={'RUNNING_MODAL'}
        return op
    def click(op,*args):
        return op.modal(fake,ev(*args))
    fake=NS(area=area,mode='OBJECT',scene=ctx.scene,collection=ctx.collection,view_layer=ctx.view_layer,
            region=region,region_data=area.spaces.active.region_3d,window_manager=NS(modal_handler_add=lambda o:None))
    count=len(bpy.data.curves)
    d=begin(cm.MR_OT_curve_draw_path)
    click(d,100,100)
    click(d,120,120)
    click(d,0,0,'BACK_SPACE')
    assert len(d.points)==1
    assert click(d,0,0,'ESC')=={'CANCELLED'} and len(bpy.data.curves)==count
    d=begin(cm.MR_OT_curve_draw_path)
    for x,y in [(120,120),(220,120),(220,220)]:
        click(d,x,y)
    assert click(d,0,0,'C')=={'FINISHED'}
    assert d.target.data.splines[0].use_cyclic_u
    fake.object=d.target
    draw=begin(cm.MR_OT_curve_pick_points)
    click(draw,120,120)
    click(draw,220,120,'LEFTMOUSE',True)
    assert draw.selected=={(0,0),(0,1)}, (draw.selected,region.width,region.height,[tuple(p) for p in d.points])
    assert click(draw,0,0,'RET')=={'FINISHED'}
    assert [v.select for v in d.target.data.splines[0].points]==[True,True,False]
    draw=begin(cm.MR_OT_curve_pick_points)
    click(draw,220,220,'LEFTMOUSE',False,True)
    assert len(draw.selected)==3
    assert click(draw,0,0,'ESC')=={'CANCELLED'}
    assert [v.select for v in d.target.data.splines[0].points]==[True,True,False]
    cm.unregister()
    print('FIRST CURVE SELECT PASS')
modal_test()



def edit_preview_test():
    from MRelay.automation import curve_modal as cm
    from types import SimpleNamespace as NS,MethodType
    bpy.ops.object.select_all(action='DESELECT')
    name=curve_ops.curve_start(ctx,'EDITPreview',[(0,0,0),(1,0,0),(1,1,0)])['operation']['object']
    obj=bpy.data.objects[name]
    obj.select_set(True)
    ctx.view_layer.objects.active=obj
    obj.data.splines[0].points[1].select=True
    area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
    class Proxy:
        window_manager=NS(modal_handler_add=lambda op:None)
        def __getattr__(self,key):
            return getattr(ctx,key)
    proxy=Proxy()
    proxy.area=area
    bpy.ops.object.mode_set(mode='EDIT')
    for key,status in [('ESC','CANCELLED'),('RET','FINISHED')]:
        op=NS(slide=False,report=lambda _,msg:print(msg))
        cls=cm.MR_OT_curve_blend_drag
        for attr in ['invoke','modal','cancel','draw_hint']:
            setattr(op,attr,MethodType(getattr(cls,attr),op))
        assert cls.poll(proxy)
        assert op.invoke(proxy,NS(mouse_x=234))=={'RUNNING_MODAL'}
        assert ctx.mode=='OBJECT'
        assert op.modal(proxy,NS(type=key,value='PRESS'))=={status}
        assert ctx.mode=='EDIT_CURVE'
    bpy.ops.object.mode_set(mode='OBJECT')
    assert len(obj.data.splines[0].points)>3
    print('FIRST CURVE EDIT PASS')
edit_preview_test()
