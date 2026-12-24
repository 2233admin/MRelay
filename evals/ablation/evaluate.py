# SPDX-License-Identifier: GPL-3.0-only
"""Same gate, camera and lights for every arm. blender -b lamp.blend --python evaluate.py -- out.png"""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import bpy; from mathutils import Vector
import MRelay
from MRelay.automation.pipeline_gate import pipeline_gate
names=[o.name for o in bpy.context.view_layer.objects if o.type=='MESH' and o.name not in ('Cube','ShadeCutter')]
for o in bpy.data.objects:
   if o.name in('Cube','ShadeCutter') or o.type=='LIGHT': o.hide_render=True
r=pipeline_gate(bpy.context,names,require_uv=True,require_materials=True)
print('GATE',r['passed'],r['triangles'],len(names),json.dumps([ (i.get('object'),i.get('code')) for i in r['routing']['tasks']]))
s=bpy.context.scene; c=bpy.data.objects.new('EV',bpy.data.cameras.new('EV')); s.collection.objects.link(c); s.camera=c; c.data.lens=70
t=Vector((0,0,.23)); c.location=t+Vector((.75,-1.1,.28)); c.rotation_euler=(t-c.location).to_track_quat('-Z','Y').to_euler()
for p,w in (((1,-1,1.4),30),((-1.2,-.6,.8),12),((0,1.2,1),20)):
   l=bpy.data.objects.new('L',bpy.data.lights.new('L','AREA')); l.data.energy=w; l.data.size=.8; l.location=p; l.rotation_euler=(t-l.location).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(l)
w=bpy.data.worlds.new('w'); s.world=w; w.color=(.5,.5,.5)
s.render.engine='CYCLES'; s.cycles.samples=48; s.render.resolution_x=s.render.resolution_y=640; s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG'; s.render.filepath=sys.argv[-1]; bpy.ops.render.render(write_still=True)
