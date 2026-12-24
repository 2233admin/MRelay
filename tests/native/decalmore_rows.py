from pathlib import Path
import bpy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
ctx=bpy.context
def call(name,**kw):
    r=mp.step(ctx,name,**kw)
    assert r['passed'],r
    return r['operation']
def layers(label,zs):
    me=bpy.data.meshes.new(label)
    me.from_pydata([(x,y,z) for z in zs for x,y in ((-3,-3),(3,-3),(3,3),(-3,3))],[],[tuple(range(i*4,i*4+4)) for i in range(len(zs))])
    uv=me.uv_layers.new()
    for i in range(len(zs)):
        for j,(x,y) in enumerate(((0,0),(1,0),(1,1),(0,1))):
            uv.data[i*4+j].uv=((x+i)/len(zs),y)
    ob=bpy.data.objects.new(label,me)
    ctx.collection.objects.link(ob)
    return ob
low=layers('Low',[0])
shell=layers('Shell',[1])
high=layers('High',[.1,.8])
for i,p in enumerate(high.data.polygons):
    high.data.materials.append(bpy.data.materials.new('Layer'+str(i)))
    p.material_index=i
ctx.view_layer.update()
match=call('decal_match',target=low.name,reference=high.name,by_face=True,reference_faces=[1])
assert match['materials']==['Layer1'],match
tex=bpy.data.images.new('Bands',2,1,alpha=True)
tex.pixels[:]=[1.,0.,0.,1.,0.,1.,0.,1.]
for select,expected in [(None,[0,1]),([0],[1,0])]:
    r=call('decal_transfer',target=low.name,reference=high.name,channels={'rgb':tex.name},cage=shell.name,source_faces=select,width=16,height=16)
    assert r['pixels']==256 and r['projection']=='CAGE'
    img=bpy.data.images[r['images']['rgb']]
    assert list(img.pixels[:2])==expected,list(img.pixels[:2])
curve=bpy.data.curves.new('Ribbon','CURVE')
curve.dimensions='3D'
curve.bevel_depth=.05
curve.splines.new('POLY')
n=curve.splines.new('NURBS')
n.points.add(3)
n.order_u=3
n.use_endpoint_u=True
for p,co in zip(n.points,[(-1,-1,0,1),(1,-1,0,2),(1,1,0,1),(-1,1,0,1)]):
    p.co=co
src=bpy.data.objects.new('NURBS',curve)
ctx.collection.objects.link(src)
ctx.view_layer.update()
for closed in (False,True):
    n.use_cyclic_u=closed
    n.use_endpoint_u=not closed
    count=len(bpy.data.curves)
    r=call('panel_mesh',target=src.name,stroke=1,surface=high.name,surface_faces=[1])
    panel=bpy.data.objects[r['object']]
    assert len(panel.data.polygons)>10 and len(bpy.data.curves)==count
    assert all(abs(v.co.z-.801)<1e-5 for v in panel.data.vertices)
    assert len(panel.data.vertices)==2*(len(panel.data.polygons)+int(not closed))
    assert len(curve.splines)==2 and abs(curve.bevel_depth-.05)<1e-5
for faces in ([],[False],[2],[0,0]):
    try:call('panel_mesh',target=src.name,stroke=1,surface=high.name,surface_faces=faces)
    except ValueError:pass
    else:raise AssertionError(faces)
print('ROWS 249 251 285')
