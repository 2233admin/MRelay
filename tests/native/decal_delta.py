from pathlib import Path
import sys,bpy,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import art_extra as ex, art_ops as art
ctx=bpy.context
assert ex._trace([1,.5,0])==0
assert abs(ex._trace([.75]*5)-.25)<1e-6
assert abs(ex._trace([.2,.9,.1,.1,1])-.25*.8/.95)<1e-6
def image(key,rgba):
    return art._write(key,rgba,'test')['operation']['image']
red=np.zeros((8,8,4),dtype=np.float32)
red[2:6,2:6,0]=red[2:6,2:6,3]=1
albedo=image('Red',red)
height=image('Height',red[...,0:1]*np.ones_like(red))
normal=image('Normal',np.full_like(red,[.5,.5,1,1]))
blue=image('Blue',np.full_like(red,[0,0,1,1]))
tiles={'A':dict(albedo=albedo,normal=normal),'B':dict(albedo=blue,normal=normal)}
r=ex.channel_atlas(ctx,tiles,width=24,padding=2,dilation=1)['operation']
assert r['height']==12 and r['regions']['A'][0]==2/24
for key,name in r['images'].items():
    im=bpy.data.images[name]
    assert json.loads(im['mrelay_regions'])==r['regions']
    assert im['mrelay_channel']==key
    assert json.loads(im['mrelay_texel_clamp'])['A'][0]==2.5/24
pixels=art._read(r['images']['albedo'])
assert pixels[4,3,0]==1 and pixels[4,3,3]==0 and pixels[4,2,0]==0
assert np.allclose(pixels[0,-1],[0,0,1,1])
bpy.ops.mesh.primitive_plane_add()
obj=ctx.object
r=ex.parallax_material(ctx,obj.name,albedo,height,layers=8,normal_image=normal)['operation']
mat=bpy.data.materials[r['material']]
pom_name=r['object']
assert sum(n.label.startswith('Height ') for n in mat.node_tree.nodes)==9
assert len(obj.data.materials)==0
assert all(link.is_valid for link in mat.node_tree.links)
assert all(n.outputs[0].is_linked for n in mat.node_tree.nodes if n.label.startswith('Height '))
assert bpy.data.images[height].colorspace_settings.name!='Non-Color'
bpy.ops.mesh.primitive_grid_add(x_subdivisions=2,y_subdivisions=2,size=2)
target=ctx.object
r=ex.transfer(ctx,target.name,obj.name,dict(albedo=blue),width=8,height=8,mask=height,dilation=1)['operation']
assert r['pixels']==16,r
out=art._read(r['images']['albedo'])
assert out[2,1,2]==1 and out[2,1,3]==0 and out[2,0,2]==0
print('DECAL DELTA PASS')
# Check the material actually compiles and renders in Cycles without writing a file.
scene=ctx.scene
for o in scene.objects:
    if o.type=='MESH':
        o.hide_render=o.name!=pom_name
scene.render.engine='CYCLES'
scene.cycles.samples=1
scene.cycles.use_denoising=False
scene.render.resolution_x=scene.render.resolution_y=32
scene.render.resolution_percentage=100
scene.camera.location=(1,0,3)
scene.camera.rotation_euler=(-scene.camera.location).to_track_quat('-Z','Y').to_euler()
assert bpy.ops.render.render(write_still=False)=={'FINISHED'}
print('POM CYCLES PASS')
