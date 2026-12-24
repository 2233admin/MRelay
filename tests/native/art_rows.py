from pathlib import Path
from types import SimpleNamespace
import math,sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import art_ops,trim_ops as tr,mesh_trial
ctx=bpy.context
art_ops.register()
box=ctx.object
base=box.data
r=tr.trim_cut(ctx,box.name,(0,0,0),(1,0,0),.25)
assert r['passed'] and len(r['operation']['edges'])==8
assert sum(e.use_seam for e in box.data.edges)==8
assert len(box.data.polygons)==14
assert box.data.uv_layers.active is not None
mesh_trial.swap(box)
assert box.data==base
try:tr.trim_cut(ctx,box.name,(0,0,2),(0,0,1))
except ValueError:pass
else:raise AssertionError()
assert box.data==base
area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
region=next(r for r in area.regions if r.type=='WINDOW')
class Sim:
    target=box
    handle=True
    width=0.
    seam=True
    first=None
    def finish(self):self.handle=None
    def report(self,*args):print(args)
sim=Sim()
sim.area=area
sim.region=region
with ctx.temp_override(area=area,region=region):
    assert tr.MR_OT_trim_cut.modal(sim,ctx,SimpleNamespace(type='ESC'))=={'CANCELLED'}
    sim.handle=True
    old=tr._screen_plane
    try:
        tr._screen_plane=lambda ctx,start,end:((0,0,0),(1,0,0))
        for event in ('PRESS','RELEASE'):
            out=tr.MR_OT_trim_cut.modal(sim,ctx,SimpleNamespace(type='LEFTMOUSE',value=event,mouse_region_x=1,mouse_region_y=2))
        assert out=={'FINISHED'} and len(box.data.polygons)==10
    finally:
        tr._screen_plane=old
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16)
sphere=ctx.object
curve=bpy.data.curves.new('Arc','CURVE')
curve.dimensions='3D'
spline=curve.splines.new('POLY')
spline.points.add(4)
for i,p in enumerate(spline.points):
    p.co=(1.05*math.cos(.4*i),1.05*math.sin(.4*i),.08,1)
obj=bpy.data.objects.new('Arc',curve)
ctx.collection.objects.link(obj)
ctx.view_layer.update()
r=tr.panel_mesh(ctx,obj.name,surface=sphere.name,width=.08,subdivisions=5,max_distance=.2)
assert r['passed'],r
panel=bpy.data.objects[r['operation']['object']]
assert len(panel.data.polygons)==20
assert all(.98<v.co.length<1.01 for v in panel.data.vertices)
assert max(p.uv.x for p in panel.data.uv_layers.active.data)>.999
try:tr.panel_mesh(ctx,obj.name,surface=sphere.name,max_distance=.001)
except ValueError:pass
else:raise AssertionError()
art_ops.unregister()
print('ART ROWS PASS')
# Exercise the tablet HTML with a second, camera-less drawing surface on loopback.
import os,shutil,subprocess,time,json
from MRelay.automation import tablet
scene=ctx.scene
scene.camera=None
scene['mr_canvas_active']='row'
scene['mr_ink_row']='[]'
image=bpy.data.images.new('row',width=640,height=360)
image.pixels.foreach_set([.2,.4,.6,1]*(640*360))
image.update()
image.pack()
scene['mr_image_row']=image
url=tablet.start(seconds=50)
js=r"""
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({channel:'msedge',headless:true});
 try{
 const p=await b.newPage({viewport:{width:1100,height:720},hasTouch:true});
 p.setDefaultTimeout(5000);
 await p.goto(process.env.MR_PEN_URL);
 await p.getByText('已连接',{exact:true}).waitFor();
 const c=p.locator('canvas');
 const box=await c.boundingBox();
 const x=box.x+box.width*.25,y=box.y+box.height*.5;
 await p.check('#palm');await p.check('#stabilize');
 await p.touchscreen.tap(x,y);
 await p.click('[data-mode=pick]');await p.mouse.click(x,y);
 assert.notEqual(await p.inputValue('#color'),'#f25a2d');
 await p.mouse.move(x,y);await p.mouse.down();
 await p.mouse.move(x+80,y+30,{steps:8});await p.mouse.up();
 await p.getByText('已送入队列',{exact:true}).waitFor();
 await p.click('[data-mode=text]');
 p.once('dialog',d=>d.accept('中文 test'));
 await p.mouse.click(x,y);
 await p.click('[data-mode=erase]');
 await p.mouse.move(x,y);await p.mouse.down();
 await p.mouse.move(x+40,y+15,{steps:5});await p.mouse.up();
 await p.evaluate(()=>serial);
 const download=p.waitForEvent('download');
 await p.click('#png');
 const file=await download;
 assert(file.suggestedFilename().endsWith('.png'));
 await file.delete();
 console.log('TABLET TOOLS PASS');
 }finally{await b.close()}
})().catch(e=>{console.error(e.name);process.exitCode=1})
"""
try:
    subprocess.run([shutil.which('node'),'-e',js],timeout=28,check=True,env={**os.environ,'MR_PEN_URL':url})
    tablet._pump()
    notes=json.loads(scene['mr_ink_row'])
    assert [n['kind'] for n in notes]==['pen','text','erase']
    assert len(notes[0]['points'])>=3 and notes[1]['text']=='中文 test'
finally:
    tablet.stop()
print('TABLET TOOL PERSIST PASS')
from MRelay.automation import suite
import numpy as np
# A rear square occluded on its left half by an independent front surface.
m=bpy.data.meshes.new('Overlap')
m.from_pydata([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0),(-1,-1,.5),(0,-1,.5),(0,1,.5),(-1,1,.5)],[],[(0,1,2,3),(4,5,6,7)])
ob=bpy.data.objects.new('Layered',m)
ctx.collection.objects.link(ob)
ctx.view_layer.update()
r=suite.project(ctx,ob,(0,0,0),2,2,2,offset=0)
assert r['passed'],r
out=bpy.data.objects[r['operation']['object']]
assert abs(sum(f.area for f in out.data.polygons)-4)<1e-5
assert all(abs(f.center.z-(.5 if f.center.x<0 else 0))<1e-6 for f in out.data.polygons)
key=art_ops._write('orm',np.full((4,4,4),(.4,.5,.9,1),np.float32),'test')['operation']['image']
r=art_ops.material(ctx,out.name,key,orm_image=key,normal_image=key,height_image=key)
mat=bpy.data.materials[r['operation']['material']]
bs=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
assert bs.inputs['Roughness'].links[0].from_socket.name=='Green'
assert bs.inputs['Metallic'].links[0].from_socket.name=='Blue'
assert bs.inputs['Base Color'].links[0].from_node.blend_type=='MULTIPLY'
assert bs.inputs['Normal'].links[0].from_node.inputs['Normal'].is_linked
assert bpy.data.images[key].colorspace_settings.name!='Non-Color'
print('VISIBLE SURFACE ORM PASS')
m.materials.append(mat)
other=bpy.data.materials.new('Other')
m.materials.append(other)
m.polygons[1].material_index=1
r=art_ops.match(ctx,out.name,ob.name,by_face=True,max_distance=.1)
assert set(r['operation']['materials'])=={mat.name,other.name}
copy=bpy.data.objects[r['operation']['object']]
assert all(copy.data.materials[f.material_index]==(other if f.center.x<0 else mat) for f in copy.data.polygons)
for mode,expected in [('multiply',.25),('screen',.75),('overlay',.5),('erase',0)]:
    r=art_ops.compose(ctx,[key,key],modes=['normal',mode])
    px=art_ops._read(r['operation']['image'])[0,0]
    assert abs(px[3 if mode=='erase' else 1]-expected)<.012
print('MATERIAL MATCH BLEND PASS')
