# SPDX-License-Identifier: GPL-3.0-only
"""The flip phone of the reference, built from the numbers lookdev.picture_camera reads off the picture."""
import json, math
from pathlib import Path
import bpy, bmesh, numpy as np
from mathutils import Matrix, Vector
from parts import *
HERE=Path(__file__).parent
D=json.load((HERE/'data/phone.json').open()); L,T=D['L'],D['T']
SUN=Vector((-3.5,.72,1)).normalized()
RED,DARK=(.68,.37,.27),(.045,.012,.014)
def slab(name,x0,x1,y0,y1,z0,z1,c,r=.03,bevel=.016,col=None):
    """A plate with corners rounded in plan and softened edges."""
    bm=bmesh.new(); pts=[]
    for cx,cy,a in ((x1-r,y1-r,0),(x0+r,y1-r,90),(x0+r,y0+r,180),(x1-r,y0+r,270)):
        for k in range(7): t=math.radians(a+k*15); pts.append((cx+r*math.cos(t),cy+r*math.sin(t)))
    lo=[bm.verts.new((*p,z0)) for p in pts]; hi=[bm.verts.new((*p,z1)) for p in pts]; n=len(pts)
    bm.faces.new(hi); bm.faces.new(lo[::-1]); [bm.faces.new((lo[k],lo[(k+1)%n],hi[(k+1)%n],hi[k])) for k in range(n)]
    me=bpy.data.meshes.new(name); bm.to_mesh(me); o=add(name,me,c,col=col)
    b=o.modifiers.new('b','BEVEL'); b.width=bevel; b.segments=5; b.limit_method='ANGLE'; b.angle_limit=math.radians(50); b.harden_normals=True; return o
def textured(name,build):
    m=bpy.data.materials[name]; t=m.node_tree; out=build(t); t.links.new(out,t.nodes['Principled BSDF'].inputs['Base Color'])
def wood(t):
    co=t.nodes.new('ShaderNodeTexCoord'); mp=t.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(.55,7,1); mp.inputs['Rotation'].default_value=(0,0,-.12)
    n=t.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1.6; n.inputs['Detail'].default_value=5; n.inputs['Distortion'].default_value=.7
    r=t.nodes.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position,e[0].color=.32,(.235,.165,.11,1); e[1].position,e[1].color=.68,(.37,.28,.20,1)
    t.links.new(co.outputs['Object'],mp.inputs[0]); t.links.new(mp.outputs[0],n.inputs['Vector']); t.links.new(n.outputs[0],r.inputs[0]); return r.outputs[0]
def spots(t):
    co=t.nodes.new('ShaderNodeTexCoord'); v=t.nodes.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value=17; r=t.nodes.new('ShaderNodeValToRGB'); r.color_ramp.interpolation='CONSTANT'
    e=r.color_ramp.elements; e[0].color=(.2,.24,.27,1); e[1].position,e[1].color=.27,(.72,.78,.76,1); t.links.new(co.outputs['Object'],v.inputs['Vector']); t.links.new(v.outputs['Distance'],r.inputs[0]); return r.outputs[0]
def build():
    clear(); h=T/2; far=L/2; lid=.655
    slab('Base',-.5,.5,-far,far-.02,0,h-.0015,RED,col='Shell'); slab('Lid',-.5,.5,-far,lid,h+.0015,T-.004,RED,col='Shell')
    slab('Seam',-.488,.488,-far+.012,far-.04,h-.01,h+.01,DARK,bevel=.002,col='Dark')
    slab('Panel',-.468,.468,-far+.032,lid-.02,T-.03,T-.001,RED,r=.022,bevel=.005,col='Shell')
    # hinge: three barrels, the middle one thicker and reaching over the lid
    slab('Well',-.47,.47,.62,far-.03,h,T-.035,DARK,bevel=.004,col='Dark')
    slab('HingeL',-.5,-.305,.70,far,h,T+.006,RED,r=.012,bevel=.02,col='Shell'); slab('HingeR',.295,.5,.70,far,h,T+.006,RED,r=.012,bevel=.02,col='Shell')
    slab('HingeM',-.30,.29,.655,far+.01,h,T+.028,RED,r=.012,bevel=.022,col='Shell')
    # outer display: a raised lip round sunk glass
    x0,x1,y0,y1,w=-.150,.108,-.185,.592,.013
    for n,b in (('a',(x0-w,x1+w,y0-w,y0)),('b',(x0-w,x1+w,y1,y1+w)),('c',(x0-w,x0,y0,y1)),('d',(x1,x1+w,y0,y1))): slab('Lip'+n,*b,T-.004,T+.0045,RED,r=.004,bevel=.004,col='Shell')
    slab('Glass',x0-.002,x1+.002,y0-.002,y1+.002,T-.004,T+.002,(.86,.64,.66),r=.004,bevel=.001,col='Glass')
    for k in range(8):
        y=-.283-k*.0528; bm=bmesh.new(); bmesh.ops.create_cone(bm,cap_ends=True,segments=28,radius1=.0145,radius2=.0145,depth=.0012); me=bpy.data.meshes.new('Hole'); bm.to_mesh(me); add('Hole',me,(.10,.022,.016),loc=(-.041,y,T+.0003),col='Pit',smooth=False); m2=me.copy(); m2.materials.clear(); add('HoleLip',m2,(.86,.62,.52),loc=(-.0385,y-.0035,T-.0002),col='HoleLip',smooth=False)
    box('Table',(14,14,.1),(.42,.26,.14),loc=(0,0,-.05),smooth=False); textured('Table',wood)
    # the little bear lies on its back beyond the phone
    F=(.72,.78,.76)
    at=lambda x,y,z: tuple(on_plane(D,x,y,z))
    def limb(n,a,b,ra,rb,flat=True,col='Fur'):
        """A stuffed limb: round where it is sewn on, cut flat at the sole."""
        a,b=Vector(a),Vector(b); h=(b-a).length; pr=[(ra*math.sin(t),-ra*math.cos(t)) for t in np.linspace(0,math.pi/2,9)]
        pr+=[(ra+(rb-ra)*t+.12*rb*math.sin(math.pi*t),h*t) for t in np.linspace(.12,.9,8)]+([(rb*.98,h),(rb*.90,h+.012),(0,h+.014)] if flat else [(rb*math.cos(t),h+rb*math.sin(t)) for t in np.linspace(0,math.pi/2,9)])
        bm=bmesh.new(); N=40; vs=[[bm.verts.new((q*math.cos(k*2*math.pi/N),q*math.sin(k*2*math.pi/N),z)) for k in range(N)] for q,z in pr]
        for u,w in zip(vs,vs[1:]):
            for k in range(N): bm.faces.new((u[k],u[(k+1)%N],w[(k+1)%N],w[k]))
        bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); me=bpy.data.meshes.new(n); bm.to_mesh(me); o=add('Bear'+n,me,F,col=col); me.set_sharp_from_angle(angle=.8)
        o.matrix_world=Matrix.LocRotScale(a,(b-a).to_track_quat('Z','Y'),None)
    limb('Body',at(925,38,.17),at(1000,92,.13),.15,.165,False); ball('BearHead',.185,F,loc=at(860,14,.17),scale=(1.05,1,.95),col='Fur')
    limb('Ear',at(822,42,.20),at(812,30,.20),.066,.066,False); ball('BearButton',.026,(.35,.36,.46),loc=at(819,31,.275),col='Button')
    limb('ArmA',at(904,56,.17),at(917,112,.07),.070,.066,False); limb('ArmB',at(975,18,.16),at(1003,32,.12),.06,.06,False)
    limb('LegA',at(985,86,.19),at(1064,83,.17),.082,.088); limb('LegB',at(1030,72,.09),at(1088,126,.07),.062,.060); limb('Tail',at(960,122,.05),at(968,124,.05),.035,.035,False)
    slab('Scarf',0,.13,0,.05,0,.012,(.10,.20,.19),r=.01,bevel=.003,col='Scarf').matrix_world=Matrix.LocRotScale(Vector(at(912,42,.30)),None,None)
    textured('Fur',spots); rod('Cord',at(742,31,.17),at(800,18,.17),.013,(.6,.6,.62),col='Cord')
    # what stands between the window and the phone, cut to the shadow in the picture
    s=[Vector((*p,T)) for p in D['shadow']]; out=[Vector((.33,.98,T)),Vector((-4.2,1.75,T)),Vector((-4.2,-.10,T)),Vector((-.62,-.66,T))]
    pts=[p+SUN*(.24/SUN.z) for p in s[::-1]+out]; bm=bmesh.new(); bm.faces.new([bm.verts.new(p) for p in pts]); me=bpy.data.meshes.new('Shade'); bm.to_mesh(me); add('Shade',me,(.3,.3,.3),smooth=False).visible_camera=False
    solved_camera(D)
MOOD=dict(mood='sunset',focus='Lid')
def look(run):
    """What the one step does not know: where this lamp stands, and glass that keeps its own colour in shade."""
    sun().matrix_world=Matrix.LocRotScale(None,SUN.to_track_quat('Z','Y'),None); sun().data.angle=.004
    g=core(bpy.data.objects['Glass']).inputs
    for name,value in {'Film Shade':(1,.86,.95,1),'Film Bounce':(1,.86,.95,1),'Shade Wash':.35,'Shade Gain':.8}.items(): g[name].default_value=value
    run('toon_outline',objects=','.join(o.name for o in bpy.data.objects if o.name=='Cord' or o.name.startswith('Bear') and o.name!='BearButton'),width=1.0)
