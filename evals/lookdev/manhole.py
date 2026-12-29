# SPDX-License-Identifier: GPL-3.0-only
"""The manhole cover of the reference: its relief traced from the straightened picture (manhole_outline.py)."""
import json, math
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix,Vector
from parts import *
HERE=Path(__file__).parent
D=json.load((HERE/'data/manhole.json').open())
def build():
    clear(); J=json.load((HERE/'data/manhole_outline.json').open()); IRON=(.105,.09,.105)
    def mesh(name,ob,c,col):
        bpy.context.view_layer.update(); me=bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get())); me.materials.clear(); m=ob.matrix_world.copy(); d=ob.data; bpy.data.objects.remove(ob); bpy.data.curves.remove(d)
        o=add(name,me,c,smooth=False,col=col); o.matrix_world=m; me.shade_smooth() if hasattr(me,'shade_smooth') else None; me.set_sharp_from_angle(angle=math.radians(40)); return o
    def relief(name,parts,z0,z1,c,col,bev=.0025):
        v,f=[],[]
        for p,e,t in parts:
            n=len(v); m=len(p); v+=[(*q,z1) for q in p]+[(*q,z0) for q in p]; f+=[[n+i for i in k] for k in t]+[(n+i,n+i+m,n+j+m,n+j) for i,j in e]
        me=bpy.data.meshes.new(name); me.from_pydata(v,[],f); o=add(name,me,c,smooth=True,col=col)
        if bev:
            w=o.modifiers.new('b','BEVEL'); w.width=bev; w.segments=2; w.limit_method='ANGLE'; w.angle_limit=math.radians(50); w.harden_normals=True; w.use_clamp_overlap=True
        else: me.set_sharp_from_angle(angle=.6)
        return o
    n=256; P=[(math.cos(2*math.pi*k/n),math.sin(2*math.pi*k/n)) for k in range(n)]; plate=[[P,[[k,(k+1)%n] for k in range(n)],[list(range(n))]]]
    relief('Plate',plate,-.08,0,IRON,'Iron',0); relief('Outer',J['outer'],-.09,-.001,IRON,'Iron',.006); relief('Band',J['band'],-.03,.010,IRON,'Iron',.003); relief('Lip',J['lip'],-.02,.016,IRON,'Iron',.003); relief('Edge',J['edge'],-.05,.015,IRON,'Iron',.003)
    relief('Low',J['low'],-.01,.009,IRON,'Iron',.002); relief('High',J['high'],0,.0175,IRON,'Iron',.0018)
    relief('Rust',J['rust'],0,.0095,(.085,.052,.026),'Rust',0); relief('Deep',J['deep'],0,.0093,(.022,.018,.03),'Deep',0)
    font=bpy.data.fonts.get('Bfont') or bpy.data.fonts.load('<builtin>')
    for k,ch in enumerate('GAIROTOU'):
        cu=bpy.data.curves.new('T','FONT'); cu.font=font; cu.body=ch; cu.size=.165; cu.extrude=.005; cu.bevel_depth=.0035; cu.offset=.0; cu.align_x='CENTER'; cu.align_y='CENTER'
        a=math.radians((-76.5,-68.5,-62,-56,-48,-40.5,-33.5,-25.5)[k]); o=bpy.data.objects.new('T',cu); bpy.context.scene.collection.objects.link(o)
        o.matrix_world=Matrix.LocRotScale(Vector((.925*math.cos(a),.925*math.sin(a),.0125)),Matrix.Rotation(a+math.pi/2,3,'Z').to_quaternion(),Vector((1.0,.92,1))); mesh('Letter',o,IRON,'Iron')
    rng=np.random.default_rng(2)
    for k,s in enumerate(J['stones']):
        t=rng.uniform(-.012,.012); v=rng.uniform(.85,1.12); c=np.mean(s[0],axis=0); far=round(float(np.clip(((c[0]*.8+c[1]*.6)-.75)/1.0,0,1)),1); relief(f'Stone{k}',[s],-.12,.004+t*.35,tuple(np.array((.165,.152,.130))*v*(1-far)+np.array((.28,.32,.33))*far),f'Stone{k%5}{far:.1f}',.007)
    box('Grout',(16,16,.04),(.082,.074,.058),loc=(0,0,-.0265),smooth=False)
    solved_camera(D)
MOOD=dict(mood='dream',focus='Plate',wet=1.0)
IRON=('Plate','Outer','Band','Lip','Edge','Low','High','Letter')
def look(run):
    """Cast iron and stone as measured, and something out of frame that shades the lower right corner."""
    for o in [o for o in bpy.data.objects if o.type=='MESH']:
        g=core(o).inputs; n=o.name.split('.')[0]
        if n in IRON:
            for name,value in {'Base Color':(.200,.152,.140,1),'Film Shade':(.26,.22,.30,1),'Contact Distance':.02,'Roughness':.38,'Metal Real':.8}.items(): g[name].default_value=value
        if n.startswith('Stone'): g['Film Shade'].default_value=(.20,.27,.50,1); g['Shade Wash'].default_value=.6
    d=sun().matrix_world.to_3x3()@Vector((0,0,1)); h=2.2; q=[on_plane(D,x,y,0) for x,y in ((1290,340),(1040,640),(930,720),(1300,760))]; q[3]=q[3]+(q[3]-q[1])*4
    me=bpy.data.meshes.new('Blind'); me.from_pydata([p+d*(h/d.z) for p in q],[],[(0,1,2,3)]); o=bpy.data.objects.new('Blind',me); bpy.context.scene.collection.objects.link(o); o.visible_camera=False
