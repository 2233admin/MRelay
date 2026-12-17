from q7balance import *
import q5dry2 as atlas
vB=toq(readface('polish71')['co'])
faces7=np.isin(R[F],scope7).any(1)
def probe7(v):
 p=v[F]
 n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]));e=unit(np.roll(p,-1,axis=1)-p)
 ns=unit(np.cross(e,np.roll(e,-1,axis=1)))
 ang=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 corner=(np.cross(e,np.roll(e,-1,axis=1))*n[:,None,:]).sum(-1).min(1)
 mask=faces7
 print('mean, peak, corner',np.round([np.mean(ang[mask]**2)**.5,ang[mask].max(),corner[mask].min()],2))
 print('peak',[(R[F[j]].tolist(),round(float(ang[j]),1)) for j in np.argsort(-ang*mask)[:2]])
 d=dihed(v)
 print('bends',np.round([max(z for p,z in d.items()if np.isin(p,scope7).any()),max(z for (i,j),z in d.items()if 1154<=i<=1162 or 1154<=j<=1162),max(z for (i,j),z in d.items()if 1170<=i<1250 and j<1250),d[(446,478)],d[(419,446)],d[(1305,1306)],d[(386,417)]],2))
def smooth7(k,twt,damp=1.,contact=4.,against=1.):
 ns=ctx7.copy()
 s=sv7.replace("  L+=.5*(penalty*intense","""  tx=np.isin(R[f],scope).any(1)
  penalty[tx]+=twval
  intense[tx]=np.maximum(0.,warp[tx]-.039)
  L+=.5*(penalty*intense""").replace(" def value(u):",""" adjacent=np.isin(rm,scope).any(1)
 sharp=adjacent & ((edge_limit>.343) | ((edge_gain<kk*.6)&(edge_limit>.196)))
 edge_gain[sharp]=kk*1.15
 edge_limit[sharp]=.348
 tight=np.isin(rm,[1155,1156,1157,1158,1159,1160,1161]).any(1)
 edge_gain[tight]=np.maximum(edge_gain[tight],kk*4.3)
 edge_limit[tight]=np.minimum(edge_limit[tight],.201)
 bal=np.isin(rm,[387,1305,1315,1304,357,328,358,359,390,391,448,421]).all(1)
 edge_gain[bal]=kk*8.8
 edge_limit[bal]=.345
 edge_gain[tight]*=1.5
 for i,j0,goal in [(387,1305,.361),(328,329,.362),(1305,1315,.359),(327,1303,.377),(390,391,.371),(446,478,.332),(477,478,.372),(1157,1158,.168)]:
  ecut=(rm.min(1)==i)&(rm.max(1)==j0)
  edge_gain[ecut]=kk*21.1
  edge_limit[ecut]=np.minimum(edge_limit[ecut],goal)
 def value(u):""")
 ns.update(kk=k,scope=scope7,twval=twt);exec(s,ns)
 st=np.full_like(vB,[1.04,1.66,1.48])*damp
 st[I[np.r_[1171:1177]]]=[11.,15.,17.]
 st[I[[327,330,357,476,361,512,1024,1025,1026,1304,1305,1306]]]*=2.5
 aid=np.intersect1d(A7,atlas.active)
 aid=aid[np.isin(R[aid],np.r_[327:331,357:362,389:392,419:422,447:449,479:481,1024:1027])]
 def guidepoint(v):
  x,dd,hh=v[aid].T
  def calc(xx,zz):return atlas.depth(atlas.coeff,xx,zz)
  goal=calc(x,hh)
  dx=(calc(x+.01,hh)-calc(x-.01,hh))/.02
  dz=(calc(x,hh+.01)-calc(x,hh-.01))/.02
  grad=np.c_[-dx,np.ones(len(x)),-dz]
  return v[aid]+grad*((goal-dd)/(grad**2).sum(1))[:,None]
 def rules(v,add):
  for i,q in zip(aid,guidepoint(v)):
   scale=against*(1.27 if R[i] in [1026,1025,330]else (.43 if R[i]in [327,357,358,328,329]else 1.))
   add(np.array([i]),np.ones(1),q,scale)
  flowrules(v,add,A7,.28)
  for j in scope7:
   i=I[j]
   if j in [1306,386,417,1155]:
    p=chart(vB)[i].copy();p[2]={1306:.090,386:.548,417:.774,1155:.253}[j]
    add(np.array([i]),np.ones(1),back(p),[4.,16.,15.])
   if j in [1304,1305,387,388,358,446,477,478,508,509,510,419,479,1157,1158]:
    nh=n7[i].copy()
    if j in [446,477,478,419,479]:nh[1]+=.76;nh[2]+=.48
    if j in [358,388,1157,1158]:nh[1]+=.31
    t=contact if j in [387,358,388,446,478,477,509] else contact*.47
    add(np.array([i]),np.ones(1),nh,[.26,t,t*.87])
   if j>=1171 and j<=1176:
    add(np.array([i]),np.ones(1),v7[i],[22.,45.,44.])
   if j in [418,1156,1157,1158,1159,419,446]:
    add(np.array([i]),np.ones(1),vB[i],[6.6,1.0,.86])
 return ns["soften_mid"](1.,vB,A7,st,rules,1.,4)

def gdv(v):
 x,d,h=v[atlas.active].T;g=atlas.depth(atlas.coeff,x,h)-d
 print('RMS guide',round(float(np.mean(g*g)**.5),3),'peak',round(float(max(abs(g))),2),'arc',round(float(np.linalg.norm(v[I[1158]]-v[I[446]])),2))

