from pathlib import Path
import sys,bpy,math
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
scene=ctx.scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
history=[]
def op(t,**kw):
    r=mp.step(ctx,t,**kw)
    assert r['passed'],r
    history.append(t)
    return r['operation']
def mat(name,c,metal=0,rough=.35):
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*c,1)
    m.use_nodes=True
    n=m.node_tree.nodes.get('Principled BSDF')
    n.inputs['Base Color'].default_value=m.diffuse_color
    n.inputs['Roughness'].default_value=rough
    n.inputs['Metallic'].default_value=metal
    return m
jade=mat('Enamel',(.045,.22,.225),.35)
coal=mat('Rubber',(.014,.023,.031))
silver=mat('Aluminium',(.54,.58,.58),.87,.28)
gold=mat('Signal',(.98,.18,.018),.15)
ivory=mat('Ceramic',(.92,.84,.64))
def block(name,xyz,dim,color,rad=.03):
    bpy.ops.mesh.primitive_cube_add(size=1,location=xyz)
    o=ctx.object
    o.name=name
    for v in o.data.vertices:
        v.co=Vector([v.co[i]*dim[i] for i in range(3)])
    o.data.update()
    if rad:
        op('bevel',target=o.name,edge_ids=list(range(12)),width=rad,segments=4)
    o.data.materials.append(color)
    return o
def cyl(x,y,z,r,h,m,n=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=n,radius=r,depth=h,location=(x,y,z))
    o=ctx.object
    o.data.materials.append(m)
    mod=o.modifiers.new('Rim','BEVEL')
    mod.width=min(.012,h*.23)
    mod.segments=2
    return o
block('Base',(0,0,.24),(5.08,3.15,.45),coal,.17)
block('Seal',(0,0,.448),(4.98,3.06,.045),silver,.02)
body=block('Housing',(0,0,.72),(5.1,3.16,.53),jade,.16)
op('stash',target=body.name,action='save',name='Solid')
for j in range(9):
    x=-1.99+j*.217
    loop=[]
    for s in (1,-1):
        for i in range(9):
            a=math.pi*i/8+(.0 if s==1 else math.pi)
            loop.append((x+.065*math.cos(a),s*.8+.065*math.sin(a),.985))
    op('punch_direction',target=body.name,loop=loop,depth=.28)
    block('Vent',(x,0,.775),(.13,1.73,.08),coal,.03)
block('Control recess',(1.11,-.45,1),(2.06,1.34,.07),coal,.03)
for x in (.61,1.61):
    for j in range(19):
        a=math.radians(220-15*j)
        d=block('Scale',(x+.455*math.cos(a),-.43+.455*math.sin(a),1.044),(.063,.018,.012),ivory if j<16 else gold,.003)
        d.rotation_euler.z=a
    cyl(x,-.43,1.08,.368,.08,silver)
    cyl(x,-.43,1.22,.328,.29,coal)
    for j in range(36):
        a=math.tau*j/36
        d=block('Knurl',(x+.33*math.cos(a),-.43+.33*math.sin(a),1.225),(.018,.018,.23),coal,0)
        d.rotation_euler.z=a
    cyl(x,-.43,1.379,.295,.038,ivory if x<1 else gold)
    d=block('Pointer',(x,-.27,1.402),(.027,.22,.01),coal,.004)
for x in (-2.218,2.218):
    for y in (-1.25,1.25):
        cyl(x,y,.989,.082,.032,silver,24)
        d=block('Slot',(x,y,1.006),(.119,.018,.008),coal,0)
        d.rotation_euler.z=x*y
for j in range(5):
    cyl(1.45+j*.13,.43,1,.04,.035,gold if j<4 else coal,16)
img=op('ink_layer',width=256,height=128,color=(.97,.14,.015,1))['image']
img=op('ink_paint',image=img,points=[(20,64,1),(60,64,1),(81,94,1),(109,26,1),(144,107,1),(166,64,1),(236,64,1)],radius=6,color=(.98,.95,.74,1))['image']
label=op('decal',target=body.name,center=(.67,.64,.985),width=1.08,height=.52,depth=.025)['object']
op('decal_material',target=label,image=img)
bpy.data.objects[label].hide_render=True
bpy.data.objects[label].hide_set(True)
bpy.ops.object.text_add(location=(1.38,.8,.99))
text=ctx.object
text.data.body='M  /  06'
text.data.size=.211
text.data.materials.append(ivory)
for x in (-1.38,1.38):
    cyl(x,1.29,1.05,.14,.21,coal)
    cyl(x,1.29,1.17,.115,.07,silver)
path=op('curve_start',name='Carry',points=[(-1.38,1.29,1.18),(-1.38,1.29,2),(1.38,1.29,2),(1.38,1.29,1.18)])['object']
op('curve_edit',target=path,action='blend',indices=[1,2],radius=.32,segments=12)
op('curve_edit',target=path,action='style',thickness=.085)
bpy.data.objects[path].data.materials.append(gold)
block('Backdrop',(0,0,-.2),(200,200,.4),mat('Sand',(.55,.49,.42)),0)
for pos,energy,size in [((-4,-4,8),1000,5),((3,4,6),850,4),((4,-3,3),200,4)]:
    bpy.ops.object.light_add(type='AREA',location=pos)
    lamp=ctx.object
    lamp.rotation_euler=(-lamp.location).to_track_quat('-Z','Y').to_euler()
    lamp.data.energy=energy
    lamp.data.shape='DISK'
    lamp.data.size=size
op('world',color=(.5,.52,.58,1),strength=.5)
bpy.ops.object.camera_add(location=(4,-10,11))
cam=ctx.object
scene.camera=cam
cam.rotation_euler=(Vector((0,0,.63))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.type='ORTHO'
cam.data.ortho_scale=7.3
scene.render.engine='CYCLES'
scene.cycles.samples=12
scene.cycles.use_denoising=True
scene.render.resolution_percentage=100
op('scene_preset',action='resolution',value=(1120,840))
for a in ctx.screen.areas:
    if a.type=='VIEW_3D':
        a.spaces.active.region_3d.view_perspective='CAMERA'
        a.spaces.active.overlay.show_overlays=False
        a.spaces.active.shading.color_type='MATERIAL'
scene['MRelay_steps']=', '.join(history)
dst=Path(sys.argv[-1]).resolve()
bpy.ops.wm.save_as_mainfile(filepath=str(dst/'Studio.blend'),relative_remap=False)
op('render_copy',path=str(dst/'Studio.png'))
print('DEMO PASS',sorted(set(history)))
