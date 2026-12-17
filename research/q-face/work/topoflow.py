import sys,json
from pathlib import Path
import numpy as np
from q_form import F as F0,R as R0,I as I0,b,names,unit,degrees,cr,unid,sp,minimize,label
from scipy.interpolate import PchipInterpolator
base_data=json.loads((b/'form13.json').read_text())
def toq(a):return np.array(a)*[100,-100,-100]+[0,0,732]
def native(a):return ((a-[0,0,732])/[100,-100,-100]).tolist()
baseQ=toq(base_data[names[0]]);baseLip=toq(base_data[names[1]])
vmap={int(j):p.copy() for j,p in zip(R0,baseQ)}
fs={i:tuple(map(int,f)) for i,f in enumerate(R0[F0])}
def remove(ix):
 for i in ix:del fs[i]
extra=[]
def patch(v):
 for row1,row2 in zip(v,v[1:]):
  assert len(row1)==len(row2)
  for i in range(len(row1)-1):extra.append((row2[i],row2[i+1],row1[i+1],row1[i]))
def row(ids,pts):
 assert len(ids)==len(pts)
 for j,t in zip(ids,pts):vmap[j]=np.array(t,dtype=float)
remove([138,146,147,160,161])
U0=[300,301,326,327,357,387,386,385]
U1=[325,*range(1301,1308)]
U2=list(range(1310,1318))
tip=355
row(U0,[(0,80.85,234.65),(7.82,79.68,235.2),vmap[326].copy(),(19.,81.55,247.4),(20.,85.45,253.85),(18.75,87.45,260.9),(9.,86.9,260.65),(0.,86.35,260.3)])
row(U1,[(0,83.25,240.95),(4.08,82.82,241.2),(6.2,84.32,245.36),(12.2,84.7,249.76),(12.65,86.75,254.05),(9.9,87.2,257.34),(5.25,87.33,257.5),(0.,87.77,257.28)])
row(U2,[(0.,86.7,245.26),(2.75,86.15,245.68),(5.33,85.65,247.06),(7.38,86.97,250.11),(7.36,87.45,252.76),(5.4,87.93,254.31),(2.86,88.91,254.73),(0.,89.45,254.87)])
row([355,356,1320,1321],[(0.,92.3,249.27),(3.56,90.55,249.7),(0.,91.4,252.21),(3.59,89.97,252.29)])
patch([U0,U1,U2]);patch([[1310,1311,1312],[355,356,1313],[1320,1321,1314],[1317,1316,1315]])
# Shift the surrounding cheek and lips as connected zones. The sheet for the lip follows the orifice.
row([416,417,418],[(0.,85.35,264.37),(9.,85.86,264.68),(18.15,87.2,265.23)])
row([328,329,358,359,388,389,420],[(32.28,76.9,249.9),(45.3,69.45,251.6),(32.4,81.25,255.75),(44.65,73.,256.58),(31.1,83.64,261.27),(44.,74.6,261.63),(43.,74.25,266.36)])
row([1025,1026,1027,1028],[(38.,71.3,246.45),(29.,75.,243.65),(20.,76.95,239.35),(16.92,76.,233.52)])
def mouth(delta=-2.05):
 for i in range(1186,1250):
  if i in vmap:vmap[i][1]+=delta
 for k in [*range(1154,1163),*range(1170,1179),475,476,477,507,508]:
  x,d,h=vmap[k]
  c=PchipInterpolator([262.,265.,268.,271.,275.,279.,283.,287.,291.,295.],[86.,85.,83.4,81.9,80.,78.6,76.9,74.87,71.6,66.8])
  v=PchipInterpolator([262.,265.,268.,271.,275.,279.,283.,287.,291.,295.],[1.65,2.10,2.62,2.68,2.3,1.72,.73,-.35,-1.5,-3.])
  s=min(1.,x/21.)
  d=c(h)+v(h)*np.sin(1.57*s**1.34)**2
  vmap[k][1]=d
 return baseLip+[0.,delta,0.]
lip=mouth()
# Sculpt an independent round nose tip and a gradual return under it.
row([355,356,1320,1321],[(0.,90.9,249.6),(3.45,90.03,249.93),(0.,90.25,252.07),(3.48,89.45,252.17)])
row(U2,[(0.,86.75,244.93),(2.94,86.4,245.58),(5.55,86.1,246.99),(7.55,87.64,250.06),(7.53,87.95,253.07),(5.75,87.86,254.61),(2.85,88.42,254.88),(0.,88.65,255.1)])
row(U1,[(0.,83.45,240.82),(4.25,82.88,241.25),(6.54,84.1,244.92),(12.1,85.59,250.),(12.25,86.95,254.1),(10.25,87.10,257.),(5.2,87.15,257.73),(0.,87.18,257.8)])
row([385,386,387,416,417,418],[(0.,86.5,260.55),(9.,86.65,260.95),(18.35,87.55,260.9),(0.,85.,264.15),(8.9,85.75,264.5),(17.9,86.55,265.34)])
# Avoid a groove above the lip by contouring its entire envelope and moving the corner rings together.
def aperture():
 for k in [*range(1154,1163),*range(1170,1179),475,476,477,507,508]:
  x,d,h=vmap[k]
  h={1154:267.6,1155:267.9,1156:268.4,1157:270.8,1158:273.85,1159:277.75,1160:281.4,1161:282.85,1162:282.9,1170:270.3,1171:270.8,1172:272.4,1173:273.9,1174:275.7,1175:277.55,1176:279.2,1177:280.4,1178:280.4}.get(k,h)
  c=PchipInterpolator([262.,265.,268.,271.,275.,279.,283.,287.,291.,295.],[86.,84.77,83.7,82.5,80.65,78.85,77.44,75.10,71.8,66.8])
  v=PchipInterpolator([262.,265.,268.,271.,275.,279.,283.,287.,291.,295.],[1.6,1.85,2.,2.2,1.82,1.25,.32,-.49,-1.65,-3.])
  d=c(h)+v(h)*np.sin(1.57*min(1.,x/21.)**1.38)**2
  vmap[k][1:]=[d,h]
aperture()

# Orbital arc bends around the malar eminence, redirecting two longitudinal rows.
remove([*range(433,438),*range(148,153),*range(162,167),*range(176,181),188,189,190,191,192,564,565])
rows=[
 [327,1026,1025,1024,1023,1022,1021,332],
 [357,328,329,330,331,1350,1351,362],
 [387,358,359,360,361,1352,1353,392],
 [418,388,389,390,391,1354,1355,423],
 [1156,1356,419,420,421,422,1357,424],
 [1157,1158,446,447,448,449,450,451]]
patch(rows)
row(rows[1][1:-1],[(28.35,79.7,249.85),(37.6,75.,251.5),(47.6,68.45,253.),(58.4,58.4,252.),(67.6,47.25,248.65),(76.6,34.75,242.9)])
row(rows[2][1:-1],[(27.,83.55,256.45),(36.7,79.9,257.85),(47.5,72.,258.15),(58.7,60.85,256.55),(67.,49.3,253.8),(75.75,36.,249.5)])
row(rows[3][1:-1],[(24.9,85.95,262.75),(35.15,81.43,262.6),(46.,73.45,262.95),(58.6,60.8,261.3),(67.,49.35,259.72),(74.46,36.35,255.95)])
row([1356,420,421,422,1357],[(23.2,85.5,267.6),(43.15,74.34,266.95),(57.4,60.7,266.25),(67.3,46.6,265.55),(76.55,24.4,263.8)])
row([1157,1158,446],[(19.3,84.55,271.55),(22.7,82.45,273.95),(30.62,80.35,272.35)])
# Collapse the diamond of the old cheek fan into one turning point beside the mouth.
extra[:]=[tuple(1157 if i==1356 else i for i in f) for f in extra if set(f)!={1157,1158,1156,1356}]
# Re-route the two long converging quads under the ear into a new three-way transition.
extra[:]=[f for f in extra if set(f) not in ({1357,424,423,1355},{450,451,424,1357})]
extra.extend([(1357,450,451,1356),(451,424,423,1356),(423,1355,1357,1356)])
row([1156,1157,1158,388,389],[(16.55,85.34,267.5),(21.75,84.28,269.1),(22.65,82.19,273.4),(25.4,85.3,262.6),(35.86,81.26,262.5)])
row([422,1354,1355,1356,1357,450,451,449,424],[(65.85,47.6,265.45),(67.2,48.7,258.97),(75.6,35.42,255.5),(76.25,17.7,263.7),(71.82,36.0,264.15),(73.24,25.,268.54),(73.5,1.,266.),(64.2,45.8,270.),(77.7,-10.65,261.2)])
# Relax the crescent below the eye along the lower rim rather than its old horizontal row.
row([355,356,1320,1321],[(0.,89.97,249.55),(3.70,89.18,250.02),(0.,89.69,251.84),(3.76,89.0,252.28)])
row([1310,1311,1312,1313,1314,1315,1316,1317],[(0.,86.7,245.64),(3.15,86.25,245.9),(6.08,86.25,247.15),(7.75,87.36,250.5),(7.52,87.77,253.13),(6.13,87.91,254.52),(3.3,88.25,254.84),(0.,88.56,255.05)])
row([1302,1303,1304,1305],[(7.,84.3,245.2),(11.8,85.42,249.6),(12.4,86.9,254.1),(10.75,87.3,256.7)])
row([1027,1026,1025,1046,1045,1024],[(20.,75.4,239.2),(29.8,73.8,244.3),(38.4,69.85,247.15),(32.6,69.45,242.8),(38.85,66.33,244.85),(46.6,66.2,249.13)])
row([327,328,329,357,358],[(19.3,81.55,247.8),(28.85,79.35,250.6),(38.25,75.15,252.4),(19.55,84.94,254.0),(28.,83.42,256.8)])
row([1157,1158,1159],[(22.,84.55,269.67),(22.8,82.45,274.28),(19.4,79.7,278.9)])
# Bridge the deep temporal strip with two longitudinal chains into the mandible.
remove([113,326,327,336,337,338,339,340,341])
assert extra[-1]==(423,1355,1357,1356)
del extra[-3:]
extra.extend([(450,423,1355,1357),(261,1360,240,239),(1360,1361,262,240),(1361,693,694,262)])
trails=[[261,1360,1361,693],[282,1362,1363,708],[302,1364,1365,707],[332,1366,1367,706],[362,1368,1369,705],[392,1370,1371,704],[423,1356,1372,703],[450,451,424,702]]
patch(trails)
row([240,262,282,302,362,392],[(91.1,-8.5,193.25),(91.5,-28.1,197.3),(89.0,12.8,219.7),(87.54,14.75,230.),(84.1,20.15,247.75),(81.96,21.7,253.7)])
row([1360,1361,1362,1363,1364,1365,1366,1367,1368,1369,1370,1371,1356,1372],[
(91.4,-1.2,205.9),(92.2,-14.75,206.7),
(90.91,.4,218.9),(90.98,-12.28,217.35),
(89.37,1.5,228.75),(89.38,-11.8,226.27),
(88.2,5.,239.05),(88.56,-8.25,236.34),
(87.2,6.1,245.45),(87.41,-6.0,243.35),
(84.92,7.1,252.1),(85.97,-5.,249.7),
(81.35,7.94,258.7),(82.6,-6.3,256.)])
row([1355,1357,450,451,424],[(75.8,35.7,257.),(72.15,35.7,264.5),(72.5,24.6,268.4),(74.9,6.5,266.6),(78.7,-10.6,261.3)])

row([694],[(91.05,-41.35,205.6)])
# Same opening, roll the surrounding perioral rows into the buccal surface.
for k,xx,dy,dh in [(1155,8.1,-.35,0.),(1156,16.75,-.75,.08),(1157,23.25,-.94,.36),(1158,22.5,-.58,.05),(1159,19.45,-.32,.04),(1171,5.1,-.36,0.),(1172,10.45,-.60,.1),(1173,14.1,-.58,0.),(1174,15.1,-.55,.0),(1175,13.7,-.46,0.),(1176,10.72,-.31,0.),(1177,5.3,-.13,.05),(1160,14.6,-.23,-.05)]:
 x,d,h=vmap[k];vmap[k]=np.array([xx,d+dy,h+dh])
row([416,417,418,1154,1170,1178],[(0.,85.40,264.22),(9.5,85.32,264.52),(18.1,85.97,265.02),(0.,83.9,267.47),(0.,82.99,270.23),(0.,78.05,280.19)])
row([1302,1303,1304,1305,1314,1315],[(7.6,84.4,245.4),(12.2,85.4,249.95),(12.65,86.7,254.1),(10.7,86.9,256.96),(7.95,87.59,253.12),(6.52,87.69,254.91)])

R=np.array(list(vmap))
I=np.full(R.max()+1,-1,dtype=int);I[R]=np.arange(len(R))
F=I[np.array(list(fs.values())+extra)];assert F.min()>=0
B=np.stack(list(vmap.values()))
def adj(q):
 edges=np.sort(np.c_[F.ravel(),np.roll(F,1,axis=1).ravel()])
 E,count=np.unique(edges,axis=0,return_counts=True)
 assert np.all(count<=2)
 sides=E[count==1]
 assert set(R[sides[(q[sides,0]!=0).any(1)]].ravel())==set(range(1131,1151))
 val=np.bincount(E.ravel(),minlength=len(q));val[q[:,0]==0]=2*(val[q[:,0]==0]-2)+2
 graph={int(i):set() for i in range(len(q))}
 for i,j in E:graph[i].add(j);graph[j].add(i)
 return val,graph
val,graph=adj(B)
def status(q):
 pts=q[F];e=unit(np.roll(pts,-1,axis=1)-pts);ct=np.cross(e,np.roll(e,-1,axis=1))
 n=unit(np.cross(pts[:,2]-pts[:,0],pts[:,3]-pts[:,1]))
 mincos=(ct*n[:,None,:]).sum(-1).min(1);ns=unit(ct)
 twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 print('cage',len(q),len(F),'seam',sum(q[:,0]==0),'poles',[(int(R[i]),int(val[i])) for i in np.where((val!=4)&(q[:,2]>233)&(q[:,2]<280)&(q[:,1]>62))[0]])
 print('min corner',[(R[F[j]].tolist(),round(float(mincos[j]),3))for j in np.argsort(mincos)[:4]])
 print('peak twist',[(R[F[j]].tolist(),round(float(twist[j]),1))for j in np.argsort(-twist)[:4]])
def save(q,name):
 f={'vid':R.tolist(),'co':native(q),'faces':F.tolist(),'lip':native(lip),'U1':U1,'U2':U2,'groups':groups}
 (b/(name+'.json')).write_text(json.dumps(f))

def solve(Q,opt,stiff,rules,fac=1.,rounds=3):
 Q=Q.copy();start=Q.copy()
 f=F[np.isin(F,opt).any(1)]
 ids,inv=np.unique(f,return_inverse=True)
 ff=inv.reshape(f.shape);q0=Q[ids];at=np.searchsorted(ids,opt)
 a=ff.ravel();b=np.roll(ff,-1,axis=1).ravel();c=np.roll(ff,-2,axis=1).ravel()
 ed={}
 for i,face0 in enumerate(f):
  for j in range(4):ed.setdefault(tuple(sorted((face0[j],face0[j-1]))),[]).append(i)
 pairs=[(i,j,e)for e,t in ed.items()if len(t)==2 for i,j in [t]]
 j=np.array([t[0]for t in pairs]);k=np.array([t[1]for t in pairs])
 ee=np.stack([t[2]for t in pairs]);rm=R[ee]
 # Use dihedral energy with edge/dual-edge length weighting, plus normal variation on irregular patches.
 x,d,h=Q[ee].mean(1).T
 pt=Q[f];edge=np.linalg.norm(Q[ee[:,0]]-Q[ee[:,1]],axis=1)
 area=np.linalg.norm(np.cross(pt[:,2]-pt[:,0],pt[:,3]-pt[:,1]),axis=1)*.5
 metric=np.clip(2*edge*edge/np.maximum(1.e-5,area[j]+area[k]),.35,3.5)
 weight=metric**.72*10.5
 weight[(rm.min(1)>=1011)&(rm.max(1)<1071)]*=.54
 weight[(rm.min(1)>=1071)&(rm.max(1)<1091)]*=.018
 weight[(rm.max(1)>=693)&(rm.max(1)<775)]*=.39
 weight[(rm.max(1)>=1183)&(rm.max(1)<1300)]*=.20
 weight[(rm.max(1)>=1300)]*=1.34
 weight[(rm.max(1)>=1310)]*=.94
 weight[(rm.max(1)>=709)&(rm.max(1)<741)]*=.38
 weight[(d>65)&(h>256)&(h<286)&(rm.max(1)<1183)]*=1.25
 weight[(x<10)&(h>240)&(h<254)]*=.82
 for u,v,mult in [(355,356,.21),(356,357,2.55),(386,387,1.77),(385,386,1.6),(387,388,1.4),(325,326,1.1),(357,358,1.72),(423,703,3.2),(261,282,1.55),(282,302,1.68),(302,332,1.87),(332,362,1.85),(424,702,2.2),(424,451,1.8),(392,704,1.6),(419,420,1.65),(419,418,1.58),(417,418,1.3)]:
  weight[(rm.min(1)==min(u,v))&(rm.max(1)==max(u,v))]*=mult
 weight[(rm.max(1)>=1350)]*=1.74
 weight[(rm.max(1)>=1360)]*=1.7
 weight*=fac
 lap=sp.coo_matrix((np.r_[weight,weight,-weight,-weight],(np.r_[j,k,j,k],np.r_[j,k,k,j])),shape=(len(f),len(f))).tocsr()
 lap=sp.diags(1/np.maximum(lap.diagonal(),1.))@lap
 sel=np.where((lap.getnnz(axis=1)>3)&(R[f].max(1)<1184),1.,.06)
 sel[(R[f].min(1)>1060)&(R[f].max(1)<1151)]=.015
 sel[(R[f].max(1)>699)&(R[f].max(1)<775)]*=.12
 sel[(pt.mean(1)[:,0]<13)&(pt.mean(1)[:,2]<257)]=.02
 def accum(i,p):return np.stack([np.bincount(i,weights=w,minlength=len(ids))for w in p.T],axis=1)
 init=unid(cr(B[f[:,2]]-B[f[:,0]],B[f[:,3]]-B[f[:,1]]))
 st=stiff[opt]
 seam=((pt[:,:,0]==0).sum(1)>1)&(R[f].max(1)<1183)
 mirror=np.where(seam,9.*fac,0.)
 mirror[((pt[:,:,0]==0).sum(1)>1)&(R[f].max(1)>=1300)]=fac*8.
 mirror[pt.mean(1)[:,2]<244]*=.38
 mirror[pt.mean(1)[:,2]>289]*=.45
 mirror[(pt.mean(1)[:,2]>=244)&(pt.mean(1)[:,2]<252)]*=.22
 byeye=(R[f].max(1)>=1011)&(R[f].max(1)<1091)
 upper=np.repeat(np.where(R[f].max(1)>=1350,.945,np.where(R[f].max(1)>=1300,.86,np.where(byeye,.932,.952))),4)
 def value(u):
  u=u.reshape(-1,3);v=q0.copy();v[at]+=u;v[q0[:,0]==0,0]=0.
  p=v[b]-v[a];r=v[c]-v[a];norm=cr(p,r)
  ln=np.maximum(1.e-9,np.linalg.norm(norm,axis=1,keepdims=True));n=(norm/ln).reshape(-1,4,3)
  e=n[:,:2]-n[:,2:];dg=np.concatenate([e,-e],axis=1)
  tw=np.full((len(f),1,1),3.2*fac)
  tw[(R[f].max(1)>1183)&(R[f].max(1)<1300)]=.45*fac
  L=(tw*e*e).sum();dg*=tw
  # Extra penalty for warped quads across the lateral cheek, temple and ear root.
  warp=(e*e).sum(-1,keepdims=True)
  intense=np.maximum(0.,warp-.046)
  penalty=np.full((len(f),1,1),45.*fac)
  penalty[(R[f].max(1)>=709)&(R[f].max(1)<725)]*=.66
  penalty[(R[f].max(1)>=725)&(R[f].max(1)<779)]*=.14
  penalty[(R[f].max(1)>=1051)]*=.35
  penalty[(R[f].max(1)>=1300)]*=1.7
  penalty[(R[f].max(1)>=1350)]*=5.
  penalty[np.isin(R[f],[423,1357,1157]).any(1)]*=3.0
  penalty[np.isin(R[f],[325,355,385]).any(1)]*=1.35
  penalty[np.isin(R[f],[1021,332,239,261,262]).any(1)]*=2.
  L+=.5*(penalty*intense*intense).sum()
  zz=penalty*intense*e
  dg+=np.concatenate([zz,-zz],axis=1)
  rev=np.minimum(0,(n*init[:,None,:]).sum(-1)-.45)
  L+=26*(rev*rev).sum();dg+=26*rev[:,:,None]*init[:,None,:]
  m=n.mean(1);de=m[j]-m[k];g=de*weight[:,None];L+=(de*g).sum()
  g0=np.zeros_like(m);np.add.at(g0,j,g);np.add.at(g0,k,-g);lf=lap@m;res=lf*sel[:,None]*14.*fac
  L+=(lf*res).sum();g0+=lap.T@res
  L+=np.sum(m[:,0]**2*mirror);g0[:,0]+=m[:,0]*mirror
  dg+=g0[:,None,:]*.25
  gn=(dg-n*(dg*n).sum(-1,keepdims=True)).reshape(-1,3)/ln
  gp=cr(r,gn);gr=cr(gn,p)
  # Barrier on near-flat or near-collapsed corners.
  nxt=r-p
  lp=np.linalg.norm(p,axis=1)+1e-10;lr=np.linalg.norm(nxt,axis=1)+1e-10
  v0=p/lp[:,None];v1=nxt/lr[:,None];cs=(v0*v1).sum(-1)
  viol=np.sign(cs)*np.maximum(abs(cs)-upper,0.)
  L+=(viol@viol)*fac*630.
  g=viol[:,None]*630.*fac
  d0=(v1-cs[:,None]*v0)*(g/lp[:,None]);d1=(v0-cs[:,None]*v1)*(g/lr[:,None])
  gp+=d0-d1;gr+=d1
  grad=accum(b,gp)+accum(c,gr)-accum(a,gp+gr)
  err=W@v.ravel()-target;grad+=(W.T@err).reshape(-1,3)
  grad[q0[:,0]==0,0]=0.
  L+=err@err+(st*u*u).sum()
  return .5*L,(grad[at]+st*u).ravel()
 step=np.zeros(3*len(at))
 for _ in range(rounds):
  rows=[];col=[];vals=[];tgt=[]
  def add(ind,w,target1,cf):
   coefficient=np.broadcast_to(np.array(cf),(3,))
   for axis,rw in enumerate(coefficient):
    if rw==0:continue
    u=np.isin(ind,ids)
    if not u.any():continue
    t=(target1[axis]-w[~u]@Q[ind[~u],axis])
    rows.extend([len(tgt)]*sum(u));col.extend(np.searchsorted(ids,ind[u])*3+axis);vals.extend(w[u]*rw);tgt.append(t*rw)
  rules(Q,add)
  W=sp.csr_matrix((vals,(rows,col)),shape=(len(tgt),len(q0)*3));target=np.asarray(tgt)
  s=minimize(value,step,jac=True,method='L-BFGS-B',options={'maxiter':170,'ftol':1.e-10,'maxcor':9});step=s.x
  Q[opt]=q0[at]+step.reshape(-1,3)
 return Q

def paths():
 for i,nbr in graph.items():
  if len(nbr)!=4 or B[i,0]<.0001:continue
  ring=set()
  for face in F[(F==i).any(axis=1)]:
   k=list(face).index(i);ring.add(tuple(sorted([face[k-1],face[(k+1)%4]])))
  for l in sorted(nbr):
   for r in sorted(nbr):
    if r<=l or (l,r) in ring:continue
    yield np.array([l,i,r])
flow=list(paths())
def normals(q):
 f=q[F];n=unit(np.cross(f[:,2]-f[:,0],f[:,3]-f[:,1]))
 nv=np.zeros_like(q);np.add.at(nv,F,np.repeat(n[:,None],4,axis=1))
 nv[q[:,0]<.001,0]=0.
 return unit(nv)
def flowrules(v,add,opt,amount):
 n=normals(v)
 for line in flow:
  l,i,r=line
  if i not in opt:continue
  ls,rs=np.linalg.norm(v[[l,r]]-v[i],axis=1)
  portion=.68*rs/(rs+ls)+.16
  w=np.array([-portion,1.,portion-1.])
  sag=w@v[line]
  target=n[i]*(sag@n[i])
  t=1. if R[i]<1011 else (.75 if R[i]<1300 else .9)
  add(line,w,target,amount*t)
 for i in opt:
  if val[i]!=5:continue
  adj=np.array(list(graph[i]));t=np.r_[i,adj];w=np.r_[1.,np.full(5,-.2)]
  sag=w@v[t];target=n[i]*(sag@n[i])
  add(t,w,target,amount*.43)
groups={'09  |  Nasal · outer':U1,'10  |  Nasal · tip':U2,'11  |  Nasal · bridge':[300,325,1310,355,1320,1317,1307,385,416,1154]}
def fit(fac=1.21,straight=.98):
 x,d,h=B.T
 sel=((h>=233)&(h<292)&(x<64)&(d>35)&(R<550))|((R>=1022)&(R<=1029))|((R>=1042)&(R<=1048))|((R>=1154)&(R<1180))|(R>=1300)
 sel |= np.isin(R,[k for r in rows+trails for k in r]+[240,262,483,694,695,701,717,718])|np.isin(R,[302,331,332,422,423,424,450,451,452,481,482,483,484,1020,1041,704,705,706])
 fixed=[*label,355,1320,300,475,507,416,1170,1178]
 opt=np.where(sel&~np.isin(R,fixed))[0]
 st=np.full_like(B,[.26,.25,.4]);st[R>=1011]=[.58,.67,.75]
 st[R>=1300]=[1.4,1.73,1.4]
 st[I[[356,325,385,1320,1310,1317]]]=[.92,1.63,1.4]
 st[(R>=1154)&(R<=1178)]=[.6,1.46,.91]
 st[I[[301,386,417,1154,1155]]]=[.76,1.42,.89]
 st[R>=1350]=[.2,.21,.29]
 st[I[[424,451,452,704,705,706]]]=[1.12,.88,1.06]
 st[I[[1020,1021,1022,1041]]]=[.66,.75,.73]
 st[I[[1355,1356,1357,422,424,449,450,451]]]=[.34,1.04,1.22]
 st[R>=1360]=[.21,.77,.85]
 st[I[[282,302,362,392,240,262]]]=[.45,.92,1.]
 st[(R>=693)&(R<=708)]=[1.72,1.22,1.2]
 st[I[[717,718]]]=[1.48,1.95,2.12]
 st[I[[694,262]]]=[.56,1.01,1.62]
 st[I[[1157,1158]]]=[.66,1.85,1.1]
 st[I[[1027,1026,1025,1046,1045,327,328,329]]]=[1.15,1.6,.97]
 st[I[[356,1321]]]=[1.95,3.25,2.36]
 st[I[[417,418,1155,1156,1172,1173,1174,1175]]]=[.62,1.8,1.1]
 def rules(v,add):
  flowrules(v,add,opt,straight)
  for i in opt:
   js=list(graph[i]);ii=np.r_[i,js];w=np.r_[.6,np.full(len(js),.4/len(js))]
   add(ii,w,w@B[ii],[.4,.7,.36])
 return solve(B,opt,st,rules,fac,2)

groups['12  |  Malar · infraorbital arc']=rows[1]
groups['13  |  Malar · lateral arc']=rows[2]
groups['14  |  Temple · front']=[240,1360,1362,1364,1366,1368,1370,1356,451,483]
groups['15  |  Temple · rear']=[262,1361,1363,1365,1367,1369,1371,1372,424,425]

