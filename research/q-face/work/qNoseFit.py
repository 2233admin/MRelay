from qContinuity import *
def soften_mid(lambda_seam,Q,opt,stiff,rules,fac=1.,rounds=3):
 Q=Q.copy();start=Q.copy()
 f=F[np.isin(F,np.unique(F[np.isin(F,opt).any(1)])).any(1)]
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
 # Work on the real lower-lid roll. The return into the socket and the crease are not part of the cheek.
 peri=(h>227)&(d>22)&(x>16)&(h<282)&~np.isin(rm,np.arange(1071,1152)).any(1)&(rm.max(1)<1180)
 fold=(h>238)&(h<269)&(x<=19)&(d>65)&(rm.min(1)!=355)&(rm.max(1)<1330)
 roll=peri&(rm.max(1)>=1020)&(rm.max(1)<1069)
 edge_gain=np.where(roll,46.,np.where(peri,18.,np.where(fold,12.,0.)))*fac
 edge_limit=np.where(roll,.183,np.where(fold,.24,.22))
 xx,dd,hh=pt.mean(1).T
 socket=(xx>18)&(dd>24)&(hh>225)&(hh<264)&(R[f].max(1)>=1020)&(R[f].max(1)<1071)
 malar=(xx>12)&(dd>37)&(hh>242)&(hh<279)&(R[f].max(1)<1186)
 nose=(xx<=15)&(dd>70)&(hh>239)&(hh<266)
 fair=np.where(socket,235.,np.where(malar,164.,np.where(nose,135.,0.)))*fac
 cutoff=np.where(socket,.016,np.where(nose,.027,.02))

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
 # Match the curvature over the reflected half instead of ending the bending term at the centre.
 active_seam=((pt[:,:,0]==0).sum(1)>1)&(hh>=216.)&(hh<269.)
 mirror[active_seam]=lambda_seam*fac*np.interp(hh[active_seam],[216.,231.,241.,247.,251.,256.,265.],[6.,10.,28.,33.,24.,5.,3.])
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
  bend=np.maximum(0.,warp-cutoff[:,None,None])
  L+=.5*(fair[:,None,None]*bend*bend).sum()
  dw=fair[:,None,None]*bend*e
  dg+=np.concatenate([dw,-dw],axis=1)
  rev=np.minimum(0,(n*init[:,None,:]).sum(-1)-.45)
  L+=26*(rev*rev).sum();dg+=26*rev[:,:,None]*init[:,None,:]
  m=n.mean(1);de=m[j]-m[k];g=de*weight[:,None];L+=(de*g).sum()
  arc=np.sqrt((de*de).sum(-1)+1.e-15)
  excess=np.maximum(0.,arc-edge_limit)
  L+=(edge_gain*excess*excess).sum()
  g+=(edge_gain*excess/arc)[:,None]*de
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

