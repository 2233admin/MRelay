from arc_half import *
hand0=json.loads((b/'handNow.json').read_text())
H=np.asarray(hand0)*[100,-100,-100]+[0,0,732]
previous=json.loads((b/'ml03.json').read_text())
raw=np.asarray(previous[names[0]])*[100,-100,-100]+[0,0,732]
lipraw=np.asarray(previous[names[1]])*[100,-100,-100]+[0,0,732]
def localLip(q):
 region=(R>=1183)&(R<=1230)
 p=raw[region]
 dist,dx=cKDTree(p).query(lipraw,k=6)
 w=np.exp(-.45*(dist**2-dist[:,:1]**2));w/=w.sum(1,keepdims=True)
 lip=lipraw+np.einsum("ab,abc->ac",w,(q-raw)[region][dx])
 lip[lipraw[:,0]<.0001,0]=0.
 return lip
def reporthand(q):
 t=face(q)
 ns=t[0]
 twist=degrees((ns[:,:2]*ns[:,2:]).sum(2)).max(1)
 dx=np.linalg.norm(q-H,axis=1)
 print('peak',R[np.argmax(dx)],dx.max().round(2),'moved',sum(dx>.02),'rms',np.sqrt(np.mean(dx*dx)).round(3))
 c=q[F].mean(1)
 for name,sel in [('eye',((c[:,2]>202)&(c[:,2]<247)&(c[:,1]>15)&(R[F].max(1)<1091))),('cheek',((c[:,2]>=245)&(c[:,2]<282)&(c[:,1]>0)&(R[F].max(1)<1150))),('mouth',((R[F].max(1)>=1151)&(R[F].max(1)<1196)))]:
  xs=twist[sel];print(name,round(np.mean(xs),2),round(np.percentile(xs,90),2),round(xs.max(),2))
 print('pole move',[(i,round(float(dx[I[i]]),2))for i in label])
 print('delta lip',np.round((localLip(q)-lipraw).mean(0),3))
def baseline():
 (b/'handBaseline.json').write_text(json.dumps({names[0]:hand0,names[1]:previous[names[1]],names[2]:json.loads((b/'arc08.json').read_text())[names[2]]}))

def fair(Q,opt,stiff,rules,fac=1.,rounds=3):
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
 for u,v,mult in [(355,356,11.8),(356,357,1.85),(386,387,1.48),(385,386,1.6),(387,388,1.4),(325,326,1.3),(357,358,1.42),(423,703,3.2),(261,282,1.55),(282,302,1.68),(302,332,1.87),(332,362,1.85),(424,702,2.2),(424,451,1.8),(392,704,1.6),(419,420,1.65),(419,418,1.58),(417,418,1.3)]:
  weight[(rm.min(1)==min(u,v))&(rm.max(1)==max(u,v))]*=mult
 weight*=fac
 lap=sp.coo_matrix((np.r_[weight,weight,-weight,-weight],(np.r_[j,k,j,k],np.r_[j,k,k,j])),shape=(len(f),len(f))).tocsr()
 lap=sp.diags(1/np.maximum(lap.diagonal(),1.))@lap
 sel=np.where((lap.getnnz(axis=1)>3)&(R[f].max(1)<1184),1.,.06)
 sel[(R[f].min(1)>1060)&(R[f].max(1)<1151)]=.015
 sel[(R[f].max(1)>699)&(R[f].max(1)<775)]*=.12
 sel[(pt.mean(1)[:,0]<13)&(pt.mean(1)[:,2]<257)]=.02
 def accum(i,p):return np.stack([np.bincount(i,weights=w,minlength=len(ids))for w in p.T],axis=1)
 init=unid(cr(H[f[:,2]]-H[f[:,0]],H[f[:,3]]-H[f[:,1]]))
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
  penalty[np.isin(R[f],[325,355,385,1021,332,239,261,262]).any(1)]*=3.0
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

def polish(fac=3.75,stiff=.165):
 x,d,h=H.T
 mask=((h>126)&(x>=0)&(d>-65)&(R<693))
 mask|=((R>=1011)&(R<1071))|((R>=1151)&(R<1200))
 mask|=np.isin(R,[693,694,695,696,697,698,699,700,701,702,703,704,705,706,707,708])
 mask|=(R>=709)&(R<=724)
 pin=list(label)+[300,355,571,668,1186,1194]
 pin+=[i0+j for i0 in (1011,1031,1051)for j in (-1,0,1,2,3,4,5,6) if i0+j>=1011]
 opt=np.where(mask&~np.isin(R,pin))[0]
 strength=np.full((len(H),3),stiff)
 strength[(R>=1151)&(R<1168)]*=1.1
 strength[R>=1168]*=2.5
 strength[R>=1183]*=7.
 strength[(R>=1051)&(R<=1070)]*=2.
 strength[(R>=693)&(R<709)]*=1.65
 strength[(R>=709)&(R<=724)]*=16.
 strength[(R>=717)&(R<=719)]*=1.5
 strength[(R>=1011)&(R<1071)]*=2.
 strength[h<205]*=2.
 strength[h>291]*=2.2
 # Keep the user's sculpted landmarks; relax free neighbours, preserving broad displaced volumes.
 n=face(H)[1];nv=np.zeros_like(H)
 np.add.at(nv,F,np.repeat(n[:,None],4,axis=1));nv=unit(nv)
 def terms(q,add):
  # Fit the front stations while holding the user's edit under the jaw and at the eye.
  goal={
   325:(0,85.1,241.8), 356:(5.1,91.25,251.5), 385:(0.,94.0,255.0),
   386:(9.8,91.9,256.), 416:(0.,90.6,262.), 417:(10.,90.35,263.), 418:(18.8,90.,264.),
   1154:(0.,88.85,267.1), 1155:(8.,89.0,267.5),1170:(0,87.25,270.4),
   357:(19.7,85.8,254.7),358:(31.3,80.6,256.),387:(19.55,89.2,258.3),
   327:(19.7,81.,246.8),328:(33.6,75.,251.),
  }
  for k,t in goal.items():
   af=.9 if k in (357,358,387,327,328)else 1.55
   add(np.array([I[k]]),np.ones(1),np.array(t),np.array([.45,af,.54]))
  for i in opt:
   adj=A[i].indices;w=np.r_[.65,np.full(len(adj),.35/len(adj))];js=np.r_[i,adj]
   add(js,w,w@H[js],.65 if R[i]<693 else .44)
  for i in [385,416,475,507,539,571,1154,1162,1170,1178]:
   j=I[i];a=j+1
   if R[a]!=i+1:continue
   dd,hh=nv[j,1:];ds=abs(dd)
   add(np.array([j,a]),np.array([1.,-1.]),H[j]-H[a],[0,.4,.4])
  for p0 in [232,259,280,300,325,355,385,416,475,507,539,571]:
   i=I[p0];j=i+1
   if R[j]==p0+1:
    add(np.array([i,j]),np.array([1.,-1.]),(H[i]-H[j])*.65,[0,.55,.48])
 v=fair(H,opt,strength,terms,fac=fac,rounds=1);v[H[:,0]==0,0]=0.
 return v


