from q7scan import *
p70=chart(v7)
def mouth_angles(v):
 p=chart(v)
 for row in [[1317,1307,385,416,1154,1170,1186],[1306,386,417,1155,1171,1187]]:
  line=p[I[row]]
  tt,ww=line[:,1:].T
  deg=np.degrees(np.arctan2(np.diff(ww),np.diff(tt)))
  print('section',row[0],np.round(deg,2),'delta',round(float(abs(np.diff(deg)).max()),2))
def record7(v0,v,title):
 save7(v,title)
 diff=np.linalg.norm(v-v0,axis=-1)
 print('changed',np.sum(diff>.0002),'peak',round(float(diff.max()),3))
def nose7(fac=.85,amount=1.):
 guide={1307:.15,385:.052,416:-.208,1154:-.564,1170:-.736,1306:.187,386:.606,417:.812,1155:.228,1171:-.362,1156:2.685,418:2.776,387:1.55}
 relevant=list(guide)+[1303,1304,1305,1314,1315,1316,357,328,358]
 free=I[relevant]
 target=p70.copy()
 # Physical change is only in local surface height. X,H remain restrained around the visible lip and the tip.
 for j,goal in guide.items():
  i=I[j];target[i,2]+=(goal-target[i,2])*amount
 for j,acc in [[1307,-.26],[385,.43],[416,.07],[386,.3],[417,.09],[1155,-.24],[1156,.15]]:
  target[I[j],1]+=acc*amount
 v=v7.copy();v[free]=back(target[free]);v[I[1305],0]-=.22
 st=np.full_like(v,[2.95,2.,1.98])
 st[I[[1170,1171]]]*=11.
 st[I[[1316,358,1315,1314,1304]]]=[2.,5.7,4.5]
 ww={1307:14.,385:16.,416:12.,1154:6.9,386:8.,417:8.,1306:9.,1155:4.9,1156:2.1,387:2.75,418:3.1}
 ns2['kk']=89.
 def rules(z,add):
  flowrules(z,add,free,.21)
  for j in [358,1314,1315,1316]:
   i=I[j];add(np.array([i]),np.ones(1),v[i],[1.5,3.4,3.4])
  for j,w in ww.items():
   i=I[j]
   add(np.array([i]),np.ones(1),v[i],[.9,w,w])
 return ns2['soften_mid'](1.3,v,free,st,rules,fac,4)
def check7(v):
 d=dihed(v)
 def peak(p):
  g=[(d[e],e)for e in d if p(*e)]
  return np.round([np.mean([i[0]for i in g]),max(g)[0]],2).tolist(),max(g)[1]
 print('centre',peak(lambda a,b:b in (1307,385,416,417,386,1154,1155,1306) and a!=355))
 print('ring',peak(lambda a,b:a>=1170 and b<1250),'outer',peak(lambda a,b:(1154<=a<1163)or(1154<=b<1163)))
 facecheck(v)

