# SPDX-License-Identifier: GPL-3.0-only
"""Small builders both scenes share."""
import math, bpy, numpy as np, bmesh
from mathutils import Vector, Matrix
def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
def mat(name,c):
    m=bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(*c,1); return m
def add(name,me,c,loc=(0,0,0),rot=(0,0,0),scale=(1,1,1),bevel=0,smooth=True,col=None):
    o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    o.location,o.rotation_euler,o.scale=loc,rot,scale; me.materials.append(mat(col or name,c))
    if smooth:
        for p in me.polygons: p.use_smooth=True
    if bevel:
        b=o.modifiers.new('b','BEVEL'); b.width=bevel; b.segments=4; b.limit_method='ANGLE'; b.harden_normals=True
    return o
def box(name,size,c,**k):
    bm=bmesh.new(); bmesh.ops.create_cube(bm,size=1); bmesh.ops.scale(bm,vec=size,verts=bm.verts); me=bpy.data.meshes.new(name); bm.to_mesh(me); return add(name,me,c,**k)
def ball(name,r,c,seg=48,**k):
    bm=bmesh.new(); bmesh.ops.create_uvsphere(bm,u_segments=seg,v_segments=seg//2,radius=r); me=bpy.data.meshes.new(name); bm.to_mesh(me); return add(name,me,c,**k)
def rod(name,a,b,r,c,r2=None,col=None,seg=16):
    a,b=Vector(a),Vector(b); bm=bmesh.new(); bmesh.ops.create_cone(bm,cap_ends=True,segments=seg,radius1=r,radius2=r if r2 is None else r2,depth=(b-a).length)
    me=bpy.data.meshes.new(name); bm.to_mesh(me); o=add(name,me,c,col=col)
    o.matrix_world=Matrix.LocRotScale((a+b)/2,(b-a).to_track_quat('Z','Y'),None); return o

def solved_camera(data):
    """The camera as solved from the picture: turn holds right, down and ahead as columns."""
    cam=bpy.data.objects.new('Cam',bpy.data.cameras.new('Cam')); bpy.context.scene.collection.objects.link(cam)
    cam.matrix_world=Matrix(data['rot']).to_4x4()@Matrix.Diagonal((1,-1,-1,1)); cam.matrix_world.translation=data['cam']
    cam.data.lens=data['lens']; cam.data.shift_x,cam.data.shift_y=data['shift']; cam.data.clip_start=.01; bpy.context.scene.camera=cam; return cam
def on_plane(data,x,y,z):
    """Where the pixel (x, y) of the 1280 by 717 picture meets the height z."""
    f=data['lens']/36*1280; c=np.array(data['cam']); sx,sy=data['shift']
    d=np.array(data['rot'])@np.array([(x-640+sx*1280)/f,(y-358.5-sy*1280)/f,1]); return Vector(c+d*(z-c[2])/d[2])
def core(obj):
    from mrelay.lookdev import toon_ops
    return toon_ops.npr_node(obj.material_slots[0].material)
def sun():
    from mrelay.lookdev import toon_ops
    return bpy.data.objects[toon_ops.SUN]
