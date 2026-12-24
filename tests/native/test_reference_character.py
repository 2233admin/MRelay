# SPDX-License-Identifier: GPL-3.0-only
"""Run in a factory-startup background Blender process."""
import bpy
import sys
from pathlib import Path
from mathutils import Vector

assert bpy.app.background
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
from MRelay.automation.reference_character import brief

MRelay.register()
ctx=bpy.context
front=bpy.data.images.new('Front',width=100,height=100,alpha=True)
front.pixels.foreach_set([.25,.36,.55,1.]*10000)
front.update()
params=dict(image=front.name,bounds=[.12,.06,.88,.94],chin=.56,swatches={'hair':[.4,.25]})
before=ctx.active_object
count=len(bpy.data.objects)
for wrong in (dict(image='not-loaded.png'),dict(bounds=[0,0,1,0]),dict(chin=.97),
              dict(swatches={'hair':[-.1,0]}),dict(limit_exclusive=12001)):
    try:
        mp.step(ctx,'reference_character',**(params|wrong))
    except ValueError:
        pass
    else:
        raise AssertionError(wrong)
assert len(bpy.data.objects)==count
guide={'right':dict(image=front.name,origin='inferred',bounds=[.2,.05,.68,.95])}
r=mp.step(ctx,'reference_character',views=guide,**params)
op=r['operation']
assert ctx.active_object==before and set(ctx.selected_objects)=={before}
assert r['passed'] and 0<r['triangles']<12000,r['routing']
assert set(op['brief']['uncertain'])=={'left','right','back'} and op['brief']['depth']<1
assert op['brief']['palette']['hair'].startswith('#40')
assert len(op['cameras'])==5
assert brief(**params,views={'right':dict(guide['right'],origin='observed')})['uncertain']==['left','back']
rig=bpy.data.objects[op['rig']]
eye=next(bpy.data.objects[n] for n in op['names'] if bpy.data.objects[n]['part']=='eye.L')
assert eye.data.shape_keys.key_blocks['Blink'].value==0
def sample(obj):
    ctx.view_layer.update()
    evaluated=obj.evaluated_get(ctx.evaluated_depsgraph_get())
    return evaluated.matrix_world @ evaluated.data.vertices[0].co
rest=sample(eye)
head=rig.pose.bones['head']
head.rotation_mode='XYZ'
head.rotation_euler.y=.16
assert (sample(eye)-rest).length>.01
head.rotation_euler.y=0
eye.data.shape_keys.key_blocks['Blink'].value=1
assert (sample(eye)-rest).length>.001
eye.data.shape_keys.key_blocks['Blink'].value=0
assert (sample(eye)-rest).length<1e-4
assert bpy.ops.mrelay.reference_character(image=front.name)=={'FINISHED'}
assert len(ctx.scene.collection.children)>=2
print('REFERENCE PASS',r['triangles'])
MRelay.unregister()
