import json
from PIL import Image,ImageDraw,ImageFont
R="/tmp/v/pt/"; b=json.load(open(R+"b.json"))
F=lambda s,w="Medium":ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc",s,index=2)
import os
if not os.path.exists("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"): F=lambda s,w="":ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",s,index=2)
g=[("头",["skull","brow","cheek","jaw","eye","nose","mouth","ear"]),("躯干",["neck","shoulder","chest","waist","hips"]),("手臂和手",["upper_arm","elbow","forearm","wrist","palm","thumb","fingers"]),("腿和脚",["thigh","knee","calf","ankle","foot"])]
d={x["id"]:x for x in b}; CW,IH,C=600,196,4
def cut(p):
    im=Image.open(p).convert("RGB"); 
    from PIL import ImageChops
    bb=ImageChops.difference(im,Image.new("RGB",im.size,"white")).getbbox(); im=im.crop(bb); im.thumbnail((CW-30,IH-16)); return im
CH=44+2*IH+30
rows=sum(-(-len(v)//C) for _,v in g); W=C*CW+40; H=rows*CH+len(g)*60+30
o=Image.new("RGB",(W,H),"white"); D=ImageDraw.Draw(o); y=20
for t,ks in g:
    D.text((20,y),t,font=F(34),fill="#111"); y+=60
    for i,k in enumerate(ks):
        x=20+i%C*CW; yy=y+i//C*CH; e=d[k]
        D.rectangle((x,yy,x+CW-14,yy+CH-14),outline="#ccc")
        D.text((x+12,yy+6),e["label"],font=F(24),fill="#111")
        if e["wrong"]:
            w="布线不够" if any("film" in a for a in e["wrong"]) else "有多边点"
            D.text((x+CW-26,yy+8),w,font=F(21),fill="#c62828",anchor="ra")
        for j in (0,1):
            im=cut(R+f"{k}_{j}.png"); o.paste(im,(x+(CW-14-im.width)//2,yy+46+j*IH+(IH-im.height)//2))
    y+=-(-len(ks)//C)*CH
o.save("/tmp/v/素体拆解总表.png"); print(o.size)
