import bpy,sys,json,numpy as np
sys.path.insert(0,"/home/claude/wt/src")
import mrelay
from mrelay.core.ops import REGISTRY
from mrelay.asset import anatomy,parts
from mrelay.character import ops,garment
r=lambda o,**a: REGISTRY.invoke(o,a,bpy.context,actor="human")
def look(label):
    o=bpy.data.objects["Doll.Body"]; bpy.context.view_layer.update()
    home=ops._rest()[0]; cage=parts._world(o)
    same=np.arange(len(home)); size=np.ptp(home[:,2])/np.ptp(cage[:,2])
    pts,faces=parts._polygons([o],False)
    bones=anatomy.joints(cage*size,home,same,garment.skeleton(1.0))
    return anatomy.check(anatomy.Body(pts*size,faces,bones))
res={}
for n,p in (("doll",None),("woman","anime_adult_woman"),("man","anime_adult_man")):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    r("character.base",height=6.84)
    if p:
        x=r("character.proportion",preset=p); assert x.ok,x.message
    res[n]=look(n)
for a,b,c in zip(*res.values()): print("Q",a["id"],a["range"],*[("%s%s"%(z["value"],"" if z["ok"] else "✗")) for z in (a,b,c)], a.get("problem",""),b.get("problem",""))
