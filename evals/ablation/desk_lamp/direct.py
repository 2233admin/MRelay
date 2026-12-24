# SPDX-License-Identifier: GPL-3.0-only
"""Arm A: plain bpy, first attempt kept as written. blender -b --python direct.py -- lamp.blend"""
import bpy,math,sys
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
def mat(n,c,rough=.45,metal=0,emit=0):
    m=bpy.data.materials.new(n); b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'); i=b.inputs
    i['Base Color'].default_value=(*c,1); i['Roughness'].default_value=rough; i['Metallic'].default_value=metal
    if emit: i['Emission Color'].default_value=(*c,1); i['Emission Strength'].default_value=emit
    return m
def lathe(name,prof,m,seg=64):
    vs=[];fs=[];n=len(prof)
    for s in range(seg):
        a=s/seg*math.tau
        vs+=[(r*math.cos(a),r*math.sin(a),z) for r,z in prof]
    for s in range(seg):
        t=(s+1)%seg
        for k in range(n):
            j=(k+1)%n; fs.append((s*n+k,t*n+k,t*n+j,s*n+j))
    me=bpy.data.meshes.new(name); me.from_pydata(vs,[],fs); me.validate(); o=bpy.data.objects.new(name,me); bpy.context.collection.objects.link(o)
    me.materials.append(m); bpy.context.view_layer.objects.active=o; o.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.uv.smart_project(); bpy.ops.object.mode_set(mode='OBJECT'); bpy.ops.object.shade_smooth_by_angle(angle=.6); o.select_set(False); return o
black=mat('Black',(.03,.03,.035)); steel=mat('Steel',(.6,.6,.62),.25,1); red=mat('Shade',(.55,.05,.03),.35); glow=mat('Bulb',(1,.85,.6),.3,0,4)
e=1e-4
lathe('Base',[(e*0,0),(.088,0),(.09,.003),(.09,.017),(.085,.022),(0,.022)],black)
def rod(n,p,q,r):
    p,q=Vector(p),Vector(q); o=lathe(n,[(0,0),(r,0),(r,(q-p).length),(0,(q-p).length)],steel,20); o.location=p; o.rotation_euler=(q-p).to_track_quat('Z','Y').to_euler(); return o
j=(-.10,0,.30); k=(.10,0,.46)
rod('ArmLower',(0,0,.022),j,.006); rod('ArmUpper',j,k,.006)
def ball(n,c,r,m): 
    o=lathe(n,[(r*math.sin(i/12*math.pi),-r*math.cos(i/12*math.pi)) for i in range(13)],m,32); o.location=c; return o
ball('Joint',j,.014,black)
sh=lathe('ShadeCone',[(.022,.0),(.075,-.12),(.073,-.12),(.020,-.002),(0,-.002),(0,0)],red); sh.location=k; sh.rotation_euler=(0,-.35,0)
b=ball('Bulb',(0,0,0),.026,glow); b.location=Vector(k)+sh.rotation_euler.to_matrix()@Vector((0,0,-.075))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
