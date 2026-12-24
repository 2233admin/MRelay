from m6fit import *
a6=toq(readface('oralA')['co'])
def bend6(v):
 p=v[F];n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 edges={}
 for j,ff in enumerate(F):
  for k,l in zip(ff,np.roll(ff,1)):
   edges.setdefault(tuple(sorted([k,l])),[]).append(j)
 ill=[];corner=[];mouth=[]
 for (i,j),pp in edges.items():
  if len(pp)<2:continue
  x,d,h=v[[i,j]].mean(0)
  if h<235 or h>286 or d<33 or x>70 or np.isin(R[[i,j]],np.r_[1061:1151]).any():continue
  angle=float(degrees(np.array([(n[pp[0]]*n[pp[1]]).sum()]))[0])
  ar=(float(round(angle,2)),[int(R[i]),int(R[j])])
  (ill if x>25 else corner if h<264 else mouth).append(ar)
 for a in [ill,corner,mouth]:
  print(len(a),np.round(np.percentile([u[0]for u in a],[50,90,100]),2),'peak',sorted(a,reverse=True)[:6])

def warp6(x,t,amount=2.26):
 # Displace the whole support along depth. Mouth region, not the separate eye or brow layers.
 return -amount*np.exp(-((x/18.9)**2+(x/25.)**4)-((t+1.)/14.3)**2-((t+1.)/19.6)**4)

import inspect
from qNoseFit import soften_mid
from m6fit import lipsupport as lip66
innerM=np.concatenate(rings6[2:])
frR=np.r_[300,301,325,326,327,328,329,330,331,355,356,357,358,359,360,361,385,386,387,388,389,390,391,416,417,418,419,420,421,422,446,447,448,475,476,477,478,479,480,508,509,510,1023:1029,1042:1049,1154:1163,1170:1179,1301:1308,1310:1318,1320:1322]
s=inspect.getsource(soften_mid)
sx=s.replace(' def value(u):',''' midzone=((rm.max(1)<1060)|(rm.max(1)>1299))&(x<59)&(h>238)&(h<279)&(d>39)
 rollzone=(rm.max(1)>=1154)&(rm.max(1)<1186)&(d>44)
 nosezone=(x<22)&(h>241)&(h<260)&midzone
 edge_gain=np.where(midzone,kk,np.where(rollzone,kk*.52,edge_gain))
 edge_limit=np.where(midzone,.343,np.where(rollzone,.245,edge_limit))
 edge_limit[nosezone]=.374
 sel[(pt.mean(1)[:,0]<13)&(pt.mean(1)[:,2]<257)]=.44
 def value(u):''').replace('  L+=.5*(penalty*intense','''  region=((R[f].max(1)<1186)|(R[f].max(1)>1299))&(xx<62)&(hh>237)&(hh<285)&(dd>41)
  penalty[region]+=3900.
  intense[region]=np.maximum(0.,warp[region]-.048)
  L+=.5*(penalty*intense''')
ns=soften_mid.__globals__.copy();exec(sx,ns)
def base6(amount=2.26):
 v=spacing(plan6())
 idx=I[np.r_[frR,innerM]]
 x,t,w=chart(v)[idx].T
 v[idx,1]+=warp6(x,t,amount)
 return v
def solve6(amount=2.26,ff=1.,kk=70.,soft=.37,steps=3):
 v=base6(amount)
 x,d,h=v.T
 ref=v.copy()
 free=I[frR];ns.update(kk=kk)
 st=np.full_like(v,[.57,1.09,.74])
 st[I[1154:1163] if False else I[np.r_[1154:1163]]]=[.72,1.83,.78]
 st[I[np.r_[1170:1179]]]=[2.5,3.45,3.16]
 st[I[np.r_[1042:1049]]]=[2.12,2.3,2.7]
 st[I[[300,301,508,509,510,475,476,1028,421,422,448,480]]]*=2.8
 st[I[[355,1320,1317,387,358,388,1157,1158,478]]]=[1.02,3.45,2.48]
 st[I[[1304,1305,1306,1307,1310,1311,1315,1316]]]=[.89,1.96,1.42]
 st[I[[385,416]]]=[1.,1.94,1.05]
 def rules(q,add):
  flowrules(q,add,free,soft)
  for i in free:
   if R[i] in (358,387,388,1157,446,478,355,1320,1317,1316,1315):
    add(np.array([i]),np.ones(1),Q[i],[0.,1.94,.67])
   if R[i] in (385,416,1154,1155,415,1170,1171,386,417):
    add(np.array([i]),np.ones(1),ref[i],[.33,1.34,.95])
 return ns['soften_mid'](1.16,v,free,st,rules,ff,steps)
def field6(q):
 v=lip66(q)
 print('lip center',np.round(v[:,1].mean(),2),'x22 d',round(float(q[I[358],1]),2),'max move',round(float(abs(q-Q).max()),2))
 facecheck(q);bend6(q)

