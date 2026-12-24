exec(open("/tmp/pt.py").read().split("for k,((o,i),)")[0])
from mrelay.character import ops
b=logic.step("character","base"); out=[]
for k,rg in reg.items():
    d=logic.part(b,k); num,wrong=parts.measure(d,"flow",rg,obs)
    for w in (0,1): ops._picture(parts.closeup(d,rg,obs if not w else [rg[0][0]],bool(w)),root/f"{k}_{w}.png")
    out.append(dict(id=k,label=d["label"],faces=num["面"],wrong=wrong)); print("Q",k,num["面"],wrong)
(root/"b.json").write_text(json.dumps(out,ensure_ascii=False))
# face parts
f=logic.step("character","face"); print("Q",list(parts.regions(f,[o for o in bpy.data.objects if o.name in logic.owned(f,[x.name for x in bpy.data.objects])])))
