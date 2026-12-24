from fair_half import *
from mouth_shape import quality,profile
Q=np.asarray(json.loads((b/'softI.json').read_text())[names[0]])*[100,-100,-100]+[0,0,732]

B=Q.copy()
lipB=np.array(json.loads((b/'softI.json').read_text())[names[1]])*[100,-100,-100]+[0,0,732]
def sections(v,hs=(222,234,240,245,249,253,257,261,265,269,273,277,281,285,289,293,296)):
 edges=np.unique(np.sort(np.c_[F.ravel(),np.roll(F,1,axis=1).ravel()]),axis=1)
 for z0 in hs:
  a,c=v[edges].transpose(1,0,2)
  ok=(a[:,2]-z0)*(c[:,2]-z0)<0
  a,c=a[ok],c[ok]
  points=a+(c-a)*(z0-a[:,2:3])/(c[:,2:3]-a[:,2:3])
  pts=points[points[:,1]>0]
  pts=pts[np.argsort(pts[:,0])]
  if not len(pts):continue
  yield z0,pts
def widths(v):
 for z0,pts in sections(v):
  yd=[int(round(float(np.max(pts[:,0]*np.cos(t)+pts[:,1]*np.sin(t)))))for t in np.deg2rad([0.,30.,45.,60.,75.,90.])]
  print(z0,yd, 'ridge %.1f'%pts[pts[:,1].argmax(),0],'center %.1f'%pts[0,1],'ref %.1f'%profile(z0))
def makebase(depth=4.35,rise=1.60,off=0.):
 q=B.copy()
 goals={
  232:(0.,83.5,189.4),259:(0.,82.,204.),260:(8.,79.4,204.8),280:(0.,81.7,219.6),281:(7.9,78.8,219.7),
  300:(0.,84.05,234.0),301:(8.,80.8,234.6),325:(0.,87.,242.2),
  356:(6.4,91.1,251.4),357:(18.8,88.35,253.5),358:(32.2,82.4,255.25),
  327:(18.3,81.4,246.7),328:(31.9,76.8,250.4),329:(45.7,69.4,251.1),
  385:(0.,92.15+off,254.7),386:(9.45,90.95,256.0),387:(18.,91.8,258.55),388:(31.8,84.35,260.7),
  416:(0.,87.55+off,261.55),417:(9.9,89.6,262.4),418:(18.8,91.55,263.8),
  1154:(0.,84.3+off,265.8),1155:(8.,86.6,266.4),1156:(17.2,89.1,267.0),1157:(21.3,87.1,269.6),
  1158:(21.4,85.3,273.),1159:(19.35,82.45,277.),1160:(13.6,79.85,279.7),1161:(6.5,78.45,280.25),1162:(0.,78.35,280.35),
  1170:(0.,83.1+off,268.9),1171:(5.3,83.35,269.05),1172:(10.5,83.8,270.1),1173:(13.9,83.45,271.8),1174:(15.3,82.4,273.5),
  1175:(13.9,81.,275.4),1176:(10.7,79.4,276.65),1177:(5.4,78.85,277.6),1178:(0.,78.8,277.95),
  475:(0.,75.7,285.1),476:(8.0,75.3,285.15),477:(16.3,74.6,284.7),507:(0.,71.7,290.),508:(8.,71.4,289.6),
  509:(16.6,69.4,289.),539:(0.,67.3,294.1)
 }
 for key,xyz in goals.items():q[I[key]]=xyz
 delta=np.array([0.,-depth,-rise])
 q[R>=1183]+=delta
 lip=lipB+delta
 return q,lip,goals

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
 weight[(rm.max(1)>=1183)]*=.20
 weight[(rm.max(1)>=709)&(rm.max(1)<741)]*=.38
 weight[(d>65)&(h>256)&(h<286)&(rm.max(1)<1183)]*=1.25
 weight[(x<10)&(h>240)&(h<254)]*=.27
 for u,v,mult in [(355,356,6.4),(356,357,2.55),(386,387,1.77),(385,386,1.6),(387,388,1.4),(325,326,1.1),(357,358,1.72),(423,703,3.2),(261,282,1.55),(282,302,1.68),(302,332,1.87),(332,362,1.85),(424,702,2.2),(424,451,1.8),(392,704,1.6),(419,420,1.65),(419,418,1.58),(417,418,1.3)]:
  weight[(rm.min(1)==min(u,v))&(rm.max(1)==max(u,v))]*=mult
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
 mirror=np.where(seam,14.*fac,0.)
 mirror[pt.mean(1)[:,2]<244]*=.38
 mirror[pt.mean(1)[:,2]>289]*=.45
 mirror[(pt.mean(1)[:,2]>=244)&(pt.mean(1)[:,2]<252)]*=.22
 byeye=(R[f].max(1)>=1011)&(R[f].max(1)<1091)
 upper=np.repeat(np.where(byeye,.932,.952),4)
 def value(u):
  u=u.reshape(-1,3);v=q0.copy();v[at]+=u;v[q0[:,0]==0,0]=0.
  p=v[b]-v[a];r=v[c]-v[a];norm=cr(p,r)
  ln=np.maximum(1.e-9,np.linalg.norm(norm,axis=1,keepdims=True));n=(norm/ln).reshape(-1,4,3)
  e=n[:,:2]-n[:,2:];dg=np.concatenate([e,-e],axis=1)
  tw=np.full((len(f),1,1),3.2*fac)
  tw[(R[f].max(1)>1183)]=.45*fac
  L=(tw*e*e).sum();dg*=tw
  # Extra penalty for warped quads across the lateral cheek, temple and ear root.
  warp=(e*e).sum(-1,keepdims=True)
  intense=np.maximum(0.,warp-.046)
  penalty=np.full((len(f),1,1),45.*fac)
  penalty[(R[f].max(1)>=709)&(R[f].max(1)<725)]*=.66
  penalty[(R[f].max(1)>=725)&(R[f].max(1)<779)]*=.14
  penalty[(R[f].max(1)>=1051)]*=.35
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

def refine(fac=1.6,**kw):
 q,lip,goals=makebase(**kw)
 x,d,h=B.T
 region=((R<693)&(h>200)&(h<296)&(d>35)&(x<63))|((R>=1154)&(R<=1178))|((R>=1022)&(R<=1029))|((R>=1043)&(R<=1049))
 anchors=list(label)+[355,571,385,1170,1178]
 free=np.where(region&~np.isin(R,anchors))[0]
 t=np.full_like(B,.21)
 t[(R>=1011)&(R<=1060)]=[.35,.35,.5]
 t[(R>=1154)]=[.45,.38,.7]
 for idx in goals:t[I[idx]]=[.41,.72,.53]
 t[I[[325,356,386,416,417,418,1154,1155,1171,300,280]]]=[.92,1.65,.85]
 t[I[[387,418,1156,1157,1158,1159]]]=[.6,1.26,.78]
 t[I[[259,260,281,301,387,388,1156,1158,1162]]]=[.52,1.,.72]
 t[I[[356,357,386,387,417,418,1026,1027]]]=[1.26,1.4,.94]
 t[I[356]]=[1.7,1.,1.02]
 t[I[[388,420,389,1157,1158,1159,446]]]=[.58,1.24,.76]
 def rules(v,add):
  for i in free:
   js=A[i].indices
   ii=np.r_[i,js];w=np.r_[.5,np.full(len(js),.5/len(js))]
   add(ii,w,w@q[ii],[.34,.72,.4])
   if i in I[[325,356,386,416,417,418,300,301,1154,1155,1156,1170]]:
    add(np.array([i]),np.ones(1),q[i],[.6,1.,.75])
 out=solve(q,free,t,rules,fac,1)
 return out,lip
def check(out,lip,title):
 print('lip',lip.mean(0).round(2),'eye opening max',np.max(abs(out[L[3]]-B[L[3]])))
 shapecheck(out);quality(out);saveQ(out,title,lip);widths(out)

from scipy.interpolate import PchipInterpolator
seed0=makebase
def makebase(depth=2.0,rise=1.78,off=0.,bump=1.,nose=0.,bridge=0.):
 q,lip,goals=seed0(depth,rise,off)
 def point(k,xx,dd,zz):
  goals[k]=(xx,dd,zz);q[I[k]]=goals[k]
 point(280,0.,81.8+bridge,219.5)
 point(300,0.,83.45+bridge,234.)
 point(325,0.,86.5+bridge,241.85)
 point(356,5.4,91.35+nose,251.95)
 point(385,0.,94.05+nose,254.0)
 point(386,8.55,92.1,256.4)
 point(387,18.2,91.6,259.25)
 point(357,19.6,87.55,254.5)
 point(358,31.4,84.,255.7)
 point(388,31.0,85.4,260.9)
 point(327,18.7,82.35,246.3)
 point(328,32.2,79.1,250.35)
 a=PchipInterpolator([254.35,258.,262.,266.,269.8,272.,275.,279.,282.,285.6,290.,294.,296.7],[93.8+nose,91.0,89.45,87.48,85.18+(2.-depth),83.6+(2.-depth),81.34+(2.-depth),79.14+(2.-depth)*.55,77.4+(2.-depth)*.22,75.44,71.6,67.36,58.8])
 lift=PchipInterpolator([254.,258.,262.,266.,270.,274.,278.,282.,285.,290.],[-3.8,.1,2.65,3.,3.0,2.95,2.25,.72,-.7,-2.])
 for k in (416,417,418,*range(1154,1163),*range(1170,1179),475,476,477,507,508,509):
  x,dd,h=q[I[k]]
  if k in (1155,1156,1157,1158,1159,1160,1161,1162):h+=.65
  if k in (1175,1176,1177,1178):h+=.13
  if k in (418,417):h+=.43
  if k==507:continue
  b1=np.sin(min(1,x/22.)**1.39*np.pi*.5)**2
  dd=a(h)+b1*lift(h)*bump
  point(k,x,dd,h)
 for k,ds,dz in [(1028,.73,-.2),(1027,1.5,-.4),(1026,1.86,.1),(1025,1.24,.0),(1024,.22,.0),(1048,.4,.0),(1047,.97,.1),(1046,.94,.2),(1045,.55,.1)]:
  x,d,h=B[I[k]]
  point(k,x,d+ds,h+dz)
 for k,x0,d0,h0 in [(329,45.7,70.75,251.9),(359,45.1,74.0,256.8),(389,44.1,76.0,261.5),(420,43.4,75.4,266.3),(447,42.7,73.3,271.3),(330,59.5,58.6,251.1),(360,59.8,60.2,255.),(390,60.,60.6,259.7),(421,58.9,60.2,265.4),(446,31.,80.95,272.9)]:
  point(k,x0,d0,h0)
 for k in range(1186,1195):
  x,d,h=q[I[k]]
  q[I[k],1]+=.36*(x/9.)**2
 return q,lip,goals

def contour(q,axis):
 edge0=np.unique(np.sort(np.c_[F.ravel(),np.roll(F,1,axis=1).ravel()]),axis=1)
 def support(ax,ay,lo,hi):
  ts=np.arange(lo,hi,.12)
  out=np.full(len(ts),-1.)
  for u,v in edge0:
   x,y=q[[u,v]][:,[ax,ay]].T
   if max(x)<lo or min(x)>hi or abs(x[0]-x[1])<1e-6:continue
   i,j=np.searchsorted(ts,sorted(x))
   out[i:j]=np.maximum(out[i:j],y[0]+(ts[i:j]-x[0])*(y[1]-y[0])/(x[1]-x[0]))
  return np.c_[ts,out][out>0]
 z=support(axis,2,0,101)
 if axis==1:z=np.vstack([z,support(2,1,230,299)[:,::-1]])
 return z
def look(q,details=False):
 for name in ['ref1','ref2','ref3']:
  ax=int(name!='ref1');uv=C[name].copy();uv[:,0]=abs(uv[:,0])
  hull=contour(q,ax)
  d,i=cKDTree(hull).query(uv)
  print(name,'mean',d.mean().round(2),'p90',np.percentile(d,90).round(2),'max',d.max().round(2),uv[d.argmax()].round(1))
  if details:
   test=np.array(guide[name])[:,1].copy();test[:,0]=abs(test[:,0])
   dist,idx=cKDTree(hull).query(test)
   print(' '.join('%d,%d=%+.1f/%+.1f'%(x,y,u-x,v-y) for (x,y),(u,v) in zip(test,hull[idx]) if abs(u-x)+abs(v-y)>.7)[:440])

V6=np.array(json.loads((b/'form6.json').read_text())[names[0]])*[100,-100,-100]+[0,0,732]
lip6=np.array(json.loads((b/'form6.json').read_text())[names[1]])*[100,-100,-100]+[0,0,732]
def jawfit(fac=1.45,wt=.9,upper=.8,chin=1.,push=0.):
 q=V6.copy();x,d,h=q.T
 active=((x<74)&(d>18)&(h>=214)&(h<=298)&(R<693))|((R>=1154)&(R<=1178))|((R>=1023)&(R<=1029))
 anchors=[*label,355,665,666,667,668,669,670,671]
 opt=np.where(active&~np.isin(R,anchors))[0]
 st=np.full_like(q,[.28,.29,.44]);st[(R>=1020)&(R<1150)]*=3.
 guide0={
  280:(80.1,219.6),281:(78.65,220.),300:(80.9,235.25),301:(79.3,235.),325:(84.,243.),
  356:(90.6,251.85),385:(93.,254.35),386:(90.9,256.65),387:(89.8,259.25),
  416:(89.5,261.9),417:(90.,262.5),418:(91.65,264.6),1154:(87.9,266.3),1155:(88.65,266.65),
  1156:(90.4,268.7),1157:(88.75,271.4),1158:(87.3,274.7),1159:(84.35,278.8),1160:(81.8,281.9),
  1161:(80.65,282.6),1162:(80.15,282.6),
  1170:(86.15,269.15),1171:(86.7,269.4),1172:(86.8,271.25),1173:(86.35,272.55),1174:(85.7,274.3),
  1175:(84.25,276.3),1176:(82.6,277.9),1177:(81.0,279.),1178:(80.55,279.35),
  475:(77.25,286.85),476:(76.95,286.6),477:(76.3,285.8),
  507:(73.,291.55),508:(72.6,291.35),509:(71.4,289.85),510:(66.85,288.05),
  539:(67.6,295.45),540:(66.7,295.15),541:(64.,294.3),542:(61.,293.),
  571:(59.1,297.85),572:(57.5,297.4),573:(56.4,296.6),574:(54.3,295.25),
  513:(44.55,284.85),514:(35.5,282.85),515:(23.6,279.95),512:(53.45,286.45),545:(44.6,290.3),546:(39.15,288.85),547:(32.,288.)}
 for k,(d0,h0) in guide0.items():
  j=I[k];w=upper if k<355 else chin if 475<=k<=574 else wt
  q[j,1:]+=w*(np.array([d0,h0])-q[j,1:])
  st[j]=[.45,1.5,1.15]
 for k in (300,325,385,418,1156,1158,1159,475,507,539,571,513,547):st[I[k]]=[.6,2.4,2.3]
 st[I[356]]=[2.,2.3,1.4]
 q[I[356],0]=5.82
 st[I[[386,387,417,416]]]=[.6,1.9,.9]
 st[I[325],2]=5.
 st[I[300],1]=5.
 q[R>=1183,1]+=push
 q[R>=1183,2]+=.62
 skin=PchipInterpolator([260.,264.,267.,270.,273.,276.,279.,282.,286.,290.,294.],[90.0,89.15,88.0,86.65,84.8,83.1,81.35,79.6,76.95,74.1,69.35])
 bloom=PchipInterpolator([260.,264.,267.,270.,273.,276.,279.,282.,286.,290.,294.],[.55,1.45,2.02,2.12,1.97,1.44,1.08,.37,-.5,-1.55,-2.2])
 for k in [1154,1155,1156,1157,1158,1159,1160,1161,1162,*range(1170,1179)]:
  j=I[k];x0,d0,z0=q[j]
  if k>=1170:z0+=.23
  q[j,1:]=[skin(z0)+bloom(z0)*np.sin(np.pi*.5*min(1.,x0/21.)**1.19)**2,z0]
  st[j]=[.58,1.15,.64]
 st[I[[1162,1154,1170,1178]]]=[.65,2.,1.2]
 lip=lip6.copy();lip[:,1]+=push;lip[:,2]+=.62
 def rules(v,add):
  for i in opt:
   js=A[i].indices;ii=np.r_[i,js];w=np.r_[.45,np.full(len(js),.55/len(js))]
   add(ii,w,w@q[ii],[.34,.63,.44])
  for k in [1186,1194,475,507,539,571]:
   ids=I[[k,k+1]];w=np.array([1.,-1.])
   add(ids,w,w@q[ids],[0,.56,.87])
 out=solve(q,opt,st,rules,fac,1)
 return out,lip

