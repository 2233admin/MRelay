import bpy,sys,json,numpy as np,time,shutil,pathlib
sys.path.insert(0,"/home/claude/wt/src")
import mrelay
from mrelay.core.ops import REGISTRY
import mrelay.asset.ops
from mrelay.blender import prefs
from mrelay.asset import parts,logic
root=pathlib.Path("/tmp/v/pt"); shutil.rmtree(root,ignore_errors=True); root.mkdir(); prefs.session_root=root
def r(o,**a):
    x=REGISTRY.invoke(o,a,bpy.context,actor="human",log_path=root/"log")
    if not x.ok: print("Q FAIL",o,a,x.message,str(x.outputs)[:300])
    return x
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
(root/"l.json").write_text("{}")
r("character.base",height=6.84); r("asset.start",name="d"); r("asset.publish",name="d",step="plan",file="l.json")
obs=[bpy.data.objects[n] for n in ("Doll.Body","Doll.Head")]
reg=parts.regions(logic.step("character","base"),obs)
for k,((o,i),) in reg.items():
    print("Q",k,len(i),prints:=parts.prints([(o,i)])["box"])
print("Q covered",sum(len(i) for ((o,i),) in reg.values()))
for k in ("eye","mouth","chest","cheek","fingers","palm","foot","ear"):
    t=time.time(); x=r("asset.part",name="d",step="base",part=k); print("Q",x.message,x.outputs.get("numbers"),x.outputs.get("wrong"),round(time.time()-t,1))
    if x.ok: shutil.copy(root/x.outputs["picture"],f"/tmp/v/pt_{k}.png")
for k in ("eye","elbow","fingers"):
    p=parts.closeup(logic.part(logic.step("character","base"),k),reg[k],[reg[k][0][0]],True)
    from mrelay.character import ops
    ops._picture(p,pathlib.Path(f"/tmp/v/ptw_{k}.png"))
    print("Q",k,parts.measure(logic.part(logic.step("character","base"),k),"flow",reg[k],obs))
